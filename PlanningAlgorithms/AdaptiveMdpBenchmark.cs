using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using PlanningAlgorithms.Mdp;
using PlanningDES;
using PlanningDES.Problems;
using UltraDES;

namespace PlanningAlgorithms;

internal static class AdaptiveMdpBenchmark
{
    public static int Run(string[] args, TextWriter output)
    {
        int batch = ReadInt(args, "--batch", 2);
        double gamma = ReadDouble(args, "--gamma", ModifiedValueIterationSolver.DefaultGamma);

        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"=== Adaptive Autoregressive MDP Benchmark (gamma = {gamma:0.##}) ==="));
        output.WriteLine();

        var benchmarks = new (string Name, Func<ISchedulingProblem> Factory)[]
        {
            ("SmallFactory", () => new SmallFactory()),
            ("ITL", () => new IndustrialTransferLine()),
            ("LinearClusterTool", () => new LinearClusterTool()),
            ("FMS", () => new FlexibleManufacturingSystem()),
            ("EzpeletaFms", () => new EzpeletaFms()),
            ("AgvTransfer(3)", () => new AgvTransferSystem(3, true)),
            ("AgvTransfer(5)", () => new AgvTransferSystem(5, true)),
            ("ParametricFms(3,1,2)", () => new ParametricFms(3, 1, 2, true)),
            ("ReworkCell", () => new ReworkManufacturingCell()),
            ("FourMachine2B", () => new FourMachineTwoBufferSystem())
        };

        RunStandardTable(output, benchmarks, batch, gamma);
        if (batch == 2)
        {
            output.WriteLine();
            RunStandardTable(output, benchmarks, 10, gamma);
        }

        output.WriteLine();
        RunHeterogeneousAndRegimeShiftExperiments(output, gamma);

        return 0;
    }

    private static void RunStandardTable(
        TextWriter output,
        (string Name, Func<ISchedulingProblem> Factory)[] benchmarks,
        int batch,
        double gamma)
    {
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"--- Standard Benchmarks (Nominal Durations, batch = {batch}, gamma = {gamma:0.##}) ---"));
        output.WriteLine("| Problem | Static Mono | Race Mono (replans, cold->warm, ms) | Dur Mono (replans, cold->warm, ms) | Hyb Mono (replans, cold->warm, ms) | Static Lag (ms) | Hyb Lag (replans, cold->warm, ms) |");
        output.WriteLine("|---|---:|---|---|---|---|---|");

        foreach (var (name, factory) in benchmarks)
        {
            var problem = factory();
            var model = SctMdpModel.FromSystem(new MonolithicLogicalSystem(problem));

            var tMono = Stopwatch.StartNew();
            var staticMonoSol = ModifiedValueIterationSolver.Solve(model, gamma, tolerance: 1e-10);
            var (_, staticMonoMk) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(
                problem,
                batch,
                s =>
                {
                    if (!model.TryGetIndex(s, out int idx)) return [];
                    return staticMonoSol.RankedActions(idx).Select(r => (model.Events[r.EventId], r.Value)).ToArray();
                });
            tMono.Stop();

            var raceRun = AdaptiveTimedSequenceGeneration.RunMonolithic(
                problem, batch,
                new AdaptiveMdpConfig(Gamma: gamma, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.CompetingRisksRace)),
                prebuiltModel: model);

            var durRun = AdaptiveTimedSequenceGeneration.RunMonolithic(
                problem, batch,
                new AdaptiveMdpConfig(Gamma: gamma, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
                prebuiltModel: model);

            var hybRun = AdaptiveTimedSequenceGeneration.RunMonolithic(
                problem, batch,
                new AdaptiveMdpConfig(Gamma: gamma, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.Hybrid)),
                prebuiltModel: model);

            string staticLagCell = "n/a";
            string hybLagCell = "n/a";
            if (problem is IModularSchedulingProblem modular && modular.LocalSupervisors.Count > 0)
            {
                var decomp = ModularMdpDecomposition.FromProblem(modular);
                var tLag = Stopwatch.StartNew();
                var staticLagSol = LagrangianMdpSolver.Solve(decomp, new LagrangianMdpConfig(Gamma: gamma));
                var (_, staticLagMk) = AdaptiveTimedSequenceGeneration.RunStaticModular(modular, batch, staticLagSol.RankActions);
                tLag.Stop();
                staticLagCell = string.Create(CultureInfo.InvariantCulture, $"{staticLagMk:0.##} ({tLag.Elapsed.TotalMilliseconds:F1})");

                var hybLagRun = AdaptiveTimedSequenceGeneration.RunModularLagrangian(
                    modular, batch,
                    new AdaptiveMdpConfig(Gamma: gamma, UseModularLagrangian: true,
                        WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.Hybrid)),
                    prebuiltDecomp: decomp);
                hybLagCell = FormatRun(hybLagRun);
            }

            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"| {name} | {staticMonoMk:0.##} ({tMono.Elapsed.TotalMilliseconds:F1}ms) | {FormatRun(raceRun)} | {FormatRun(durRun)} | {FormatRun(hybRun)} | {staticLagCell} | {hybLagCell} |"));
        }
    }

    private static void RunHeterogeneousAndRegimeShiftExperiments(TextWriter output, double gamma)
    {
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"--- Heterogeneous, Non-Stationary Regime-Shift & Stochastic Experiments (gamma = {gamma:0.##}) ---"));
        output.WriteLine("| Scenario | Static Mono | Adaptive Mono (Hyb) | Adaptive Mono (Dur) | Static Lag | Adaptive Lag (Hyb) | Cold->Warm (Mono) | Notes |");
        output.WriteLine("|---|---:|---:|---:|---:|---:|---|---|");

        // 1. Heterogeneous Asymmetric Durations on ParametricFms(3,1,2), batch=10 (M1 slow 24, M3 fast 1)
        RunScenario(output, "ParametricFms Hetero (b=10)", () => new ParametricFms(3, 1, 2, true), 10, gamma,
            durationModel: null, seed: 42,
            overrideFn: (ev, _) => ev.ToString() switch
            {
                "p1_m1_e" => 24f,
                "p1_m3_e" => 1f,
                _ => -1f
            },
            notes: "M1 ('p1_m1_e')=24, M3 ('p1_m3_e')=1");

        // 2. Heterogeneous Asymmetric Durations on ITL, batch=10 (M1 slow 15, M2 fast 1, TU slow 12)
        RunScenario(output, "ITL Hetero (b=10)", () => new IndustrialTransferLine(), 10, gamma,
            durationModel: null, seed: 42,
            overrideFn: (ev, _) => ev.ToString() switch
            {
                "2" => 25f,
                "4" => 1f,
                "6" or "8" => 15f,
                _ => -1f
            },
            notes: "ITL M1=25, M2=1, TU=15");

        // 3. Heterogeneous Asymmetric Durations on FourMachine2B, batch=10
        RunScenario(output, "4M-2B Hetero (b=10)", () => new FourMachineTwoBufferSystem(), 10, gamma,
            durationModel: null, seed: 42,
            overrideFn: (ev, _) => ev.ToString() switch
            {
                "b1" => 12f,
                "b2" => 1f,
                "b3" => 1f,
                "b4" => 12f,
                _ => -1f
            },
            notes: "b1=12, b2=1, b3=1, b4=12");

        // 4. Regime Shift (Mid-Batch Degradation) on ITL, batch=15: after 30 uncontrollable events, M2 degrades 5x
        RunScenario(output, "ITL Regime-Shift (b=15)", () => new IndustrialTransferLine(), 15, gamma,
            durationModel: null, seed: 42,
            overrideFn: (ev, obs) => (obs >= 30 && ev.ToString() == "4") ? 20f : -1f,
            notes: "M2 ('4') degrades 5x at obs>=30");

        // 5. Regime Shift on FMS, batch=10: after 40 uncontrollable events, Lathe ('42') & Mill ('52','54') degrade ~3x
        RunScenario(output, "FMS Regime-Shift (b=10)", () => new FlexibleManufacturingSystem(), 10, gamma,
            durationModel: null, seed: 42,
            overrideFn: (ev, obs) => (obs >= 40 && (ev.ToString() == "42" || ev.ToString() == "52" || ev.ToString() == "54")) ? 95f : -1f,
            notes: "Lathe('42') & Mill('52','54') degrade to 95 at obs>=40");

        // 6. Stochastic Monte Carlo (10 seeds, TruncatedNormal CV=0.35) on ITL batch=10 and FMS batch=4
        RunStochasticScenario(output, "ITL Stochastic MC10 (b=10)", () => new IndustrialTransferLine(), 10, gamma, 10,
            new TruncatedNormalDurationModel(0.35f, 0.2f, 3.0f));
        RunStochasticScenario(output, "Agv(5) Stochastic MC10 (b=6)", () => new AgvTransferSystem(5, true), 6, gamma, 10,
            new TruncatedNormalDurationModel(0.35f, 0.2f, 3.0f));

        // Print weight-tracking verification on ITL regime shift (M2 '4' slows 5x at obs>=30).
        var itl = new IndustrialTransferLine();
        var itlModel = SctMdpModel.FromSystem(new MonolithicLogicalSystem(itl));
        var beforeShift = AdaptiveTimedSequenceGeneration.RunMonolithic(
            itl, 5,
            new AdaptiveMdpConfig(Gamma: gamma, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
            prebuiltModel: itlModel);
        var afterShift = AdaptiveTimedSequenceGeneration.RunMonolithic(
            itl, 15,
            new AdaptiveMdpConfig(Gamma: gamma, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
            dynamicDurationOverride: (ev, obs) => (obs >= 30 && ev.ToString() == "4") ? 125f : -1f,
            prebuiltModel: itlModel);
        var ev4 = itl.Events.First(e => e.ToString() == "4");
        var ev2 = itl.Events.First(e => e.ToString() == "2");
        output.WriteLine();
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"Regime-shift weight tracking (ITL, Dur EWMA): nominal w('4')={beforeShift.FinalWeights[ev4]:F3}, w('2')={beforeShift.FinalWeights[ev2]:F3} -> after 5x slowdown of '4' (25->125): w('4')={afterShift.FinalWeights[ev4]:F3}, w('2')={afterShift.FinalWeights[ev2]:F3} (ratio w('2')/w('4') = {afterShift.FinalWeights[ev2] / afterShift.FinalWeights[ev4]:F2}x)"));
    }

    private static void RunScenario(
        TextWriter output,
        string label,
        Func<ISchedulingProblem> factory,
        int batch,
        double gamma,
        IDurationModel? durationModel,
        int seed,
        Func<AbstractEvent, int, float>? overrideFn,
        string notes)
    {
        var problem = factory();
        var model = SctMdpModel.FromSystem(new MonolithicLogicalSystem(problem));
        var staticMonoSol = ModifiedValueIterationSolver.Solve(model, gamma, tolerance: 1e-10);

        var (_, staticMonoMk) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(
            problem, batch,
            s => model.TryGetIndex(s, out int idx)
                ? staticMonoSol.RankedActions(idx).Select(r => (model.Events[r.EventId], r.Value)).ToArray()
                : [],
            durationModel, new Random(seed), overrideFn);

        var hybMono = AdaptiveTimedSequenceGeneration.RunMonolithic(
            problem, batch,
            new AdaptiveMdpConfig(Gamma: gamma, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.Hybrid)),
            durationModel, new Random(seed), overrideFn, prebuiltModel: model);

        var durMono = AdaptiveTimedSequenceGeneration.RunMonolithic(
            problem, batch,
            new AdaptiveMdpConfig(Gamma: gamma, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
            durationModel, new Random(seed), overrideFn, prebuiltModel: model);

        string staticLagStr = "n/a", hybLagStr = "n/a";
        if (problem is IModularSchedulingProblem modular && modular.LocalSupervisors.Count > 0)
        {
            var decomp = ModularMdpDecomposition.FromProblem(modular);
            var staticLagSol = LagrangianMdpSolver.Solve(decomp, new LagrangianMdpConfig(Gamma: gamma));
            var (_, staticLagMk) = AdaptiveTimedSequenceGeneration.RunStaticModular(
                modular, batch, staticLagSol.RankActions, durationModel, new Random(seed), overrideFn);
            staticLagStr = staticLagMk.ToString("0.##", CultureInfo.InvariantCulture);

            var hybLag = AdaptiveTimedSequenceGeneration.RunModularLagrangian(
                modular, batch,
                new AdaptiveMdpConfig(Gamma: gamma, UseModularLagrangian: true,
                    WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.Hybrid)),
                durationModel, new Random(seed), overrideFn, prebuiltDecomp: decomp);
            hybLagStr = hybLag.Makespan.ToString("0.##", CultureInfo.InvariantCulture);
        }

        string cw = hybMono.ReplanCount > 0
            ? string.Create(CultureInfo.InvariantCulture, $"{hybMono.ColdStartIterations}->{hybMono.AverageWarmStartIterations:F1} ({hybMono.ReplanCount}r)")
            : string.Create(CultureInfo.InvariantCulture, $"{hybMono.ColdStartIterations} (0r)");

        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"| {label} | {staticMonoMk:0.##} | {hybMono.Makespan:0.##} | {durMono.Makespan:0.##} | {staticLagStr} | {hybLagStr} | {cw} | {notes} |"));
    }

    private static void RunStochasticScenario(
        TextWriter output,
        string label,
        Func<ISchedulingProblem> factory,
        int batch,
        double gamma,
        int trials,
        IDurationModel durationModel)
    {
        var problem = factory();
        var model = SctMdpModel.FromSystem(new MonolithicLogicalSystem(problem));
        var staticMonoSol = ModifiedValueIterationSolver.Solve(model, gamma, tolerance: 1e-10);
        ModularMdpDecomposition? decomp = problem is IModularSchedulingProblem m && m.LocalSupervisors.Count > 0
            ? ModularMdpDecomposition.FromProblem(m) : null;
        LagrangianMdpSolution? staticLagSol = decomp is not null
            ? LagrangianMdpSolver.Solve(decomp, new LagrangianMdpConfig(Gamma: gamma)) : null;

        double sumStaticMono = 0, sumHybMono = 0, sumDurMono = 0, sumStaticLag = 0, sumHybLag = 0;
        double sumWarmIter = 0;
        int coldIter = 0, totalReplans = 0;

        for (int t = 0; t < trials; t++)
        {
            int seed = 100 + t;
            var (_, sm) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(
                problem, batch,
                s => model.TryGetIndex(s, out int idx)
                    ? staticMonoSol.RankedActions(idx).Select(r => (model.Events[r.EventId], r.Value)).ToArray()
                    : [],
                durationModel, new Random(seed));
            sumStaticMono += sm;

            var hm = AdaptiveTimedSequenceGeneration.RunMonolithic(
                problem, batch,
                new AdaptiveMdpConfig(Gamma: gamma, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.Hybrid)),
                durationModel, new Random(seed), prebuiltModel: model);
            sumHybMono += hm.Makespan;
            coldIter = hm.ColdStartIterations;
            totalReplans += hm.ReplanCount;
            if (hm.ReplanCount > 0) sumWarmIter += hm.AverageWarmStartIterations;

            var dm = AdaptiveTimedSequenceGeneration.RunMonolithic(
                problem, batch,
                new AdaptiveMdpConfig(Gamma: gamma, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
                durationModel, new Random(seed), prebuiltModel: model);
            sumDurMono += dm.Makespan;

            if (problem is IModularSchedulingProblem mod && decomp is not null && staticLagSol is not null)
            {
                var (_, sl) = AdaptiveTimedSequenceGeneration.RunStaticModular(
                    mod, batch, staticLagSol.RankActions, durationModel, new Random(seed));
                sumStaticLag += sl;

                var hl = AdaptiveTimedSequenceGeneration.RunModularLagrangian(
                    mod, batch,
                    new AdaptiveMdpConfig(Gamma: gamma, UseModularLagrangian: true,
                        WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.Hybrid)),
                    durationModel, new Random(seed), prebuiltDecomp: decomp);
                sumHybLag += hl.Makespan;
            }
        }

        string slStr = decomp is not null ? (sumStaticLag / trials).ToString("0.##", CultureInfo.InvariantCulture) : "n/a";
        string hlStr = decomp is not null ? (sumHybLag / trials).ToString("0.##", CultureInfo.InvariantCulture) : "n/a";
        string cw = totalReplans > 0
            ? string.Create(CultureInfo.InvariantCulture, $"{coldIter}->{sumWarmIter / trials:F1} ({totalReplans / (double)trials:F1}r/ep)")
            : string.Create(CultureInfo.InvariantCulture, $"{coldIter} (0r)");

        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"| {label} | {sumStaticMono / trials:0.##} | {sumHybMono / trials:0.##} | {sumDurMono / trials:0.##} | {slStr} | {hlStr} | {cw} | Mean over {trials} seeds (CV=0.35) |"));
    }

    private static string FormatRun(AdaptiveMdpRunResult run)
    {
        if (!run.Sequence.Completed) return "incomplete";
        string iterStr = run.ReplanCount > 0
            ? string.Create(CultureInfo.InvariantCulture, $"{run.ColdStartIterations}->{run.AverageWarmStartIterations:F1}")
            : string.Create(CultureInfo.InvariantCulture, $"{run.ColdStartIterations}->-");
        return string.Create(CultureInfo.InvariantCulture,
            $"{run.Makespan:0.##} ({run.ReplanCount}r, {iterStr}, {run.SolveMilliseconds:F1}ms)");
    }

    private static int ReadInt(string[] args, string flag, int fallback)
    {
        int i = Array.IndexOf(args, flag);
        return i >= 0 && i + 1 < args.Length && int.TryParse(args[i + 1], NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) && v > 0
            ? v : fallback;
    }

    private static double ReadDouble(string[] args, string flag, double fallback)
    {
        int i = Array.IndexOf(args, flag);
        return i >= 0 && i + 1 < args.Length && double.TryParse(args[i + 1], NumberStyles.Float, CultureInfo.InvariantCulture, out double v) && v >= 0 && v < 1
            ? v : fallback;
    }
}
