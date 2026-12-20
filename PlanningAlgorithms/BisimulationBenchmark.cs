using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using PlanningAlgorithms.Mdp;
using PlanningDES;
using PlanningDES.Problems;
using PlanningDES.Simulation;
using UltraDES;

namespace PlanningAlgorithms;

/// <summary>Comparison table of monolithic MVI and exact bisimulation MDP reduction.</summary>
internal static class BisimulationBenchmark
{
    internal static int Run(string[] args, TextWriter output)
    {
        int batch = 2;
        double gamma = ModifiedValueIterationSolver.DefaultGamma;
        for (int i = 0; i < args.Length - 1; i++)
        {
            if (args[i] == "--batch" && int.TryParse(args[i + 1], NumberStyles.Integer, CultureInfo.InvariantCulture, out int b)) batch = b;
            if (args[i] == "--gamma" && double.TryParse(args[i + 1], NumberStyles.Float, CultureInfo.InvariantCulture, out double g) && g < 1) gamma = g;
        }

        var problems = new List<(string Name, ISchedulingProblem Problem)>
        {
            ("SmallFactory", new SmallFactory()),
            ("IndustrialTransferLine", new IndustrialTransferLine()),
            ("LinearClusterTool", new LinearClusterTool()),
            ("FlexibleManufacturingSystem", new FlexibleManufacturingSystem()),
            ("EzpeletaFms", new EzpeletaFms()),
            ("AgvTransferSystem(3)", new AgvTransferSystem(3, true)),
            ("AgvTransferSystem(5)", new AgvTransferSystem(5, true)),
            ("ParametricFms(3,1,2)", new ParametricFms(3, 1, 2, true)),
            ("ReworkManufacturingCell", new ReworkManufacturingCell()),
            ("4M-2B counterexample", new FourMachineTwoBufferSystem())
        };

        output.WriteLine($"Exact MDP bisimulation benchmark | batch={batch} | gamma={gamma.ToString(CultureInfo.InvariantCulture)}");
        output.WriteLine();
        output.WriteLine("| Problem | Mono states | Quotient states | Reduction % | Label-abstracting states | Compositional peak | Mono MVI ms | Bisim+quotient MVI ms | Compositional ms | Max |dV*| | Max |dQ*| | Makespan mono / bisim / comp |");
        output.WriteLine("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|");
        foreach (var (name, problem) in problems)
        {
            try
            {
                output.WriteLine(Row(name, problem, batch, gamma));
            }
            catch (Exception ex) when (ex is InvalidOperationException or ArgumentException or NotSupportedException)
            {
                output.WriteLine($"| {name} | failed: {ex.Message} |");
            }
        }
        return 0;
    }

    private static string Row(string name, ISchedulingProblem problem, int batch, double gamma)
    {
        var timer = Stopwatch.StartNew();
        var mono = SctMdpModel.FromSystem(new MonolithicLogicalSystem(problem));
        var monoSolution = ModifiedValueIterationSolver.Solve(mono, gamma, 1e-12);
        double monoMs = timer.Elapsed.TotalMilliseconds;

        timer.Restart();
        var quotient = MdpBisimulationReducer.Reduce(mono);
        var quotientSolution = ModifiedValueIterationSolver.Solve(quotient.Quotient, gamma, 1e-12);
        double bisimMs = timer.Elapsed.TotalMilliseconds;
        var labelAbstracting = MdpBisimulationReducer.Reduce(mono, BisimulationMode.LabelAbstracting);

        var (dv, dq) = Compare(mono, monoSolution, quotient, quotientSolution);

        string peak = "-", compMs = "-", compMake = "-";
        CompositionalReduction? comp = null;
        MviSolution? compSolution = null;
        if (problem is IModularSchedulingProblem modular && modular.LocalSupervisors.Count > 0)
        {
            timer.Restart();
            comp = CompositionalMdpBisimulation.Reduce(modular);
            compSolution = ModifiedValueIterationSolver.Solve(comp.Quotient.Quotient, gamma, 1e-12);
            double ms = timer.Elapsed.TotalMilliseconds;
            compMs = ms.ToString("F1", CultureInfo.InvariantCulture);
            peak = comp.Report.PeakStates.ToString(CultureInfo.InvariantCulture);
            var (cdv, cdq) = CompareCompositional(problem, modular, mono, monoSolution, comp, compSolution);
            dv = Math.Max(dv, cdv);
            dq = Math.Max(dq, cdq);
        }

        var table = problem.Transitions;
        var bisimSeq = TimedSequenceGeneration.Generate(problem, batch, s =>
        {
            if (!mono.TryGetIndex(s, out int x)) return [];
            return QuotientPolicy.Rank(quotientSolution, quotient.StateToBlock[x],
                table.TryGetValue(s, out var row) ? row.Keys : []);
        });
        string makespanMono = Makespan(problem, batch, TimedSequenceGeneration.Generate(problem, batch,
            s => mono.TryGetIndex(s, out int x) ? Rank(monoSolution, mono, x) : []));
        string makespanBisim = Makespan(problem, batch, bisimSeq);
        if (comp is not null && compSolution is not null && problem is IModularSchedulingProblem m2)
            compMake = Makespan(problem, batch, TimedSequenceGeneration.GenerateModular(m2, batch,
                s => QuotientPolicy.Rank(compSolution, comp.BlockOf(s), m2.GetEnabledEvents(s))));

        return string.Create(CultureInfo.InvariantCulture,
            $"| {name} | {mono.StateCount} | {quotient.QuotientStates} | {quotient.ReductionPercent:F1} | {labelAbstracting.QuotientStates} | {peak} | {monoMs:F1} | {bisimMs:F1} | {compMs} | {dv:E1} | {dq:E1} | {makespanMono} / {makespanBisim} / {compMake} |");
    }

    private static (AbstractEvent, double)[] Rank(MviSolution solution, SctMdpModel model, int state) =>
        solution.RankedActions(state).Select(r => (model.Events[r.EventId], r.Value)).ToArray();

    private static string Makespan(ISchedulingProblem problem, int batch, TimedSequence sequence)
    {
        if (!sequence.Completed) return "incomplete";
        var trace = TimedSequenceSimulator.Simulate(problem, sequence.Sequence);
        return trace.Makespan.ToString("0.##", CultureInfo.InvariantCulture);
    }

    internal static (double DeltaV, double DeltaQ) Compare(SctMdpModel mono, MviSolution sm, BisimulationQuotient q, MviSolution sq)
    {
        double dv = 0, dq = 0;
        for (int x = 0; x < mono.StateCount; x++)
        {
            int b = q.StateToBlock[x];
            dv = Math.Max(dv, Math.Abs(sm.Values[x] - sq.Values[b]));
            foreach (int a in mono.ControllableEvents[x])
                dq = Math.Max(dq, Math.Abs(sm.ControllableValue(x, a)!.Value - sq.ControllableValue(b, a)!.Value));
            if (sm.UncontrollableValue(x) is double u)
                dq = Math.Max(dq, Math.Abs(u - sq.UncontrollableValue(b)!.Value));
        }
        return (dv, dq);
    }

    private static (double, double) CompareCompositional(ISchedulingProblem problem, IModularSchedulingProblem modular,
        SctMdpModel mono, MviSolution sm, CompositionalReduction comp, MviSolution sc)
    {
        // Walk the modular product and the monolithic supervisor in parallel.
        var map = new Dictionary<ModularState, AbstractState> { [modular.InitialModularState] = problem.InitialState };
        var stack = new Stack<ModularState>();
        stack.Push(modular.InitialModularState);
        double dv = 0, dq = 0;
        var table = problem.Transitions;
        while (stack.Count > 0)
        {
            var s = stack.Pop();
            var g = map[s];
            if (!mono.TryGetIndex(g, out int x)) continue;
            int b = comp.BlockOf(s);
            dv = Math.Max(dv, Math.Abs(sm.Values[x] - sc.Values[b]));
            foreach (int a in mono.ControllableEvents[x])
                dq = Math.Max(dq, Math.Abs(sm.ControllableValue(x, a)!.Value - sc.ControllableValue(b, a)!.Value));
            if (sm.UncontrollableValue(x) is double u)
                dq = Math.Max(dq, Math.Abs(u - sc.UncontrollableValue(b)!.Value));
            foreach (var e in modular.GetEnabledEvents(s))
                if (modular.TryTransition(s, e, out var next) && next is not null && !map.ContainsKey(next))
                {
                    map[next] = table[g][e];
                    stack.Push(next);
                }
        }
        return (dv, dq);
    }
}
