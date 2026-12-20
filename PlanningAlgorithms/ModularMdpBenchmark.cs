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

namespace PlanningAlgorithms;

/// <summary>Side-by-side comparison of Monolithic MVI, TSG-LM, Factored LP (ALP), and Lagrangian Relaxation.</summary>
internal static class ModularMdpBenchmark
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

        output.WriteLine($"Formal Modular MDP benchmark | batch={batch} | gamma={gamma.ToString(CultureInfo.InvariantCulture)}");
        output.WriteLine();
        output.WriteLine("| Problem | Mono states | Local vars | V*_mono(x0) | Mono ms | TSG-LM mk | FLP V_w(x0) | FLP cert. bound | FLP ms | FLP mk | Lag L(0)->L(lambda*) | Lag ms | Lag mk | Mono mk |");
        output.WriteLine("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|");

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

        output.WriteLine();
        PrintCounterexampleDetails(output, gamma);
        return 0;
    }

    private static string Row(string name, ISchedulingProblem problem, int batch, double gamma)
    {
        var modular = (IModularSchedulingProblem)problem;

        // Monolithic MVI + TSG
        var timer = Stopwatch.StartNew();
        var mono = SctMdpModel.FromSystem(new MonolithicLogicalSystem(problem));
        var monoSol = ModifiedValueIterationSolver.Solve(mono, gamma, 1e-12);
        double monoMs = timer.Elapsed.TotalMilliseconds;
        string monoMk = Makespan(problem, TimedSequenceGeneration.Generate(problem, batch,
            s => mono.TryGetIndex(s, out int x)
                ? monoSol.RankedActions(x).Select(r => (mono.Events[r.EventId], r.Value)).ToArray()
                : []));

        // Daniel's TSG-LM additive heuristic
        var tsgLm = new LocalModularAdditivePolicy(modular, gamma);
        string tsgLmMk = Makespan(problem, TimedSequenceGeneration.GenerateModular(modular, batch, tsgLm.RankedEvents));

        // Part 1: Factored LP (ALP)
        var flp = FactoredLpSolver.Solve(modular, new FactoredLpConfig(Gamma: gamma));
        var (flpRes, _, _, _) = flp.Decomposition.ExactDiagnostics(problem, flp.Weights, gamma, mono, monoSol);
        double flpCert = flp.CertifiedErrorBound(flpRes);
        string flpMk = Makespan(problem, TimedSequenceGeneration.GenerateModular(modular, batch, flp.RankActions));

        // Part 2: Lagrangian Relaxation
        var lag = LagrangianMdpSolver.Solve(modular, new LagrangianMdpConfig(Gamma: gamma));
        string lagMk = Makespan(problem, TimedSequenceGeneration.GenerateModular(modular, batch, lag.RankActions));

        return string.Create(CultureInfo.InvariantCulture,
            $"| {name} | {mono.StateCount} | {flp.TotalVariables} | {monoSol.Values[0]:F4} | {monoMs:F1} | {tsgLmMk} | {flp.InitialUpperBound:F4} | {flpCert:F4} | {flp.SolveMilliseconds:F1} | {flpMk} | {lag.UncoordinatedUpperBound:F4} -> {lag.OptimizedUpperBound:F4} | {lag.SolveMilliseconds:F1} | {lagMk} | {monoMk} |");
    }

    private static void PrintCounterexampleDetails(TextWriter output, double gamma)
    {
        var problem = new FourMachineTwoBufferSystem();
        var mono = SctMdpModel.FromSystem(new MonolithicLogicalSystem(problem));
        var monoSol = ModifiedValueIterationSolver.Solve(mono, gamma, 1e-12);
        var tsgLm = new LocalModularAdditivePolicy(problem, gamma);
        var flp = FactoredLpSolver.Solve(problem, new FactoredLpConfig(Gamma: gamma));
        var lag = LagrangianMdpSolver.Solve(problem, new LagrangianMdpConfig(Gamma: gamma));

        // Exact counterexample state (M1=I, M2=I, M3=I, M4=W, B1=F, B2=1).
        var targetGlobal = problem.FindState("I", "I", "I", "W", "F", "1");
        var map = new Dictionary<ModularState, UltraDES.AbstractState> { [problem.InitialModularState] = problem.InitialState };
        var queue = new Queue<ModularState>();
        queue.Enqueue(problem.InitialModularState);
        ModularState? targetMod = null;

        while (queue.Count > 0)
        {
            var s = queue.Dequeue();
            var g = map[s];
            if (g.Equals(targetGlobal))
            {
                targetMod = s;
                break;
            }
            foreach (var e in problem.GetEnabledEvents(s))
                if (problem.TryTransition(s, e, out var next) && next is not null && !map.ContainsKey(next))
                {
                    map[next] = problem.Transitions[g][e];
                    queue.Enqueue(next);
                }
        }

        if (targetMod is null || targetGlobal is null) return;

        output.WriteLine("4M-2B counterexample at state (M1=I, M2=I, M3=I, M4=W, B1=F, B2=1):");
        void Dump(string label, (UltraDES.AbstractEvent Event, double Value)[] ranked)
        {
            double qa2 = ranked.First(r => r.Event.ToString() == "a2").Value;
            double qa3 = ranked.First(r => r.Event.ToString() == "a3").Value;
            string top = ranked[0].Event.ToString()!;
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"  - {label,-14}: Q(a2) = {qa2:F4}, Q(a3) = {qa3:F4} -> chooses {top}"));
        }

        mono.TryGetIndex(targetGlobal, out int mx);
        Dump("Monolithic", monoSol.RankedActions(mx).Select(r => (mono.Events[r.EventId], r.Value)).ToArray());
        Dump("TSG-LM", tsgLm.RankedEvents(targetMod));
        Dump("Factored LP", flp.RankActions(targetMod));
        Dump("Lagrangian", lag.RankActions(targetMod));
    }

    private static string Makespan(ISchedulingProblem problem, TimedSequence sequence)
    {
        if (!sequence.Completed) return "incomplete";
        var trace = TimedSequenceSimulator.Simulate(problem, sequence.Sequence);
        return trace.Makespan.ToString("0.##", CultureInfo.InvariantCulture);
    }
}
