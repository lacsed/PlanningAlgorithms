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

internal static class SemiMdpBenchmark
{
    public static int Run(string[] args, TextWriter output)
    {
        int batch = ReadInt(args, "--batch", 2);
        double gamma = ReadDouble(args, "--gamma", ModifiedValueIterationSolver.DefaultGamma);

        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"=== Continuous-Time Semi-MDP (SMDP) Benchmark (gamma = {gamma:0.##}) ==="));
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
        output.WriteLine("| Problem | beta | Static MVI | AMDP Dur | Static SMDP (iter, ms) | ASMDP Dur (replans, c->w, ms) | ASMDP Hyb (replans, c->w, ms) | Static Lag-SMDP (ms) | ASMDP Lag (replans, c->w, ms) |");
        output.WriteLine("|---|---:|---:|---:|---|---|---|---|---|");

        foreach (var (name, factory) in benchmarks)
        {
            var problem = factory();
            var model = SctMdpModel.FromSystem(new MonolithicLogicalSystem(problem));

            var staticMviSol = ModifiedValueIterationSolver.Solve(model, gamma, tolerance: 1e-10);
            var (_, staticMviMk) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(
                problem,
                batch,
                s =>
                {
                    if (!model.TryGetIndex(s, out int idx)) return [];
                    return staticMviSol.RankedActions(idx).Select(r => (model.Events[r.EventId], r.Value)).ToArray();
                });

            var amdpDur = AdaptiveTimedSequenceGeneration.RunMonolithic(
                problem, batch,
                new AdaptiveMdpConfig(Gamma: gamma, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
                prebuiltModel: model);

            var staticSmdp = SemiMdpTimedSequenceGeneration.RunMonolithic(
                problem, batch,
                new SemiMdpConfig(Gamma: gamma, Adaptive: false),
                prebuiltModel: model);

            var asmdpDur = SemiMdpTimedSequenceGeneration.RunMonolithic(
                problem, batch,
                new SemiMdpConfig(Gamma: gamma, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
                prebuiltModel: model);

            var asmdpHyb = SemiMdpTimedSequenceGeneration.RunMonolithic(
                problem, batch,
                new SemiMdpConfig(Gamma: gamma, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.Hybrid)),
                prebuiltModel: model);

            string staticLagCell = "n/a";
            string adaptLagCell = "n/a";
            if (problem is IModularSchedulingProblem mod && mod.LocalSupervisors.Count > 0)
            {
                var decomp = ModularMdpDecomposition.FromProblem(mod);
                var staticLag = SemiMdpTimedSequenceGeneration.RunModularLagrangian(
                    mod, batch,
                    new SemiMdpConfig(Gamma: gamma, Adaptive: false, UseModularLagrangian: true),
                    prebuiltDecomposition: decomp);
                staticLagCell = string.Create(CultureInfo.InvariantCulture,
                    $"{staticLag.Makespan:0.##} ({staticLag.SolveMilliseconds:0.0} ms)");

                var adaptLag = SemiMdpTimedSequenceGeneration.RunModularLagrangian(
                    mod, batch,
                    new SemiMdpConfig(Gamma: gamma, Adaptive: true, UseModularLagrangian: true,
                        WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
                    prebuiltDecomposition: decomp);
                adaptLagCell = FormatRun(adaptLag);
            }

            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"| {name} | {staticSmdp.Beta:0.####} | {staticMviMk:0.##} | {amdpDur.Makespan:0.##} | {staticSmdp.Makespan:0.##} ({staticSmdp.ColdStartIterations}, {staticSmdp.SolveMilliseconds:0.0} ms) | {FormatRun(asmdpDur)} | {FormatRun(asmdpHyb)} | {staticLagCell} | {adaptLagCell} |"));
        }
    }

    private static void RunHeterogeneousAndRegimeShiftExperiments(TextWriter output, double gamma)
    {
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"--- Heterogeneous, Non-Stationary Regime-Shift & Stochastic Scenarios (gamma = {gamma:0.##}) ---"));
        output.WriteLine("| Scenario | Static MVI | AMDP Dur | Static SMDP | ASMDP Dur (replans, c->w, ms) | ASMDP Hyb (replans, c->w, ms) | Static Lag-SMDP | ASMDP Lag (replans) | Notes |");
        output.WriteLine("|---|---:|---:|---:|---|---|---:|---|---|");

        // 1. Heterogeneous Asymmetric Durations on ParametricFms(3,1,2), batch=10
        RunScenario(output, "ParametricFms Hetero (b=10)", () => new ParametricFms(3, 1, 2, true), 10, gamma,
            durationModel: null, seed: 42,
            overrideFn: (ev, _) => ev.ToString() switch
            {
                "p1_m1_e" => 24f,
                "p1_m3_e" => 1f,
                _ => -1f
            },
            notes: "M1 ('p1_m1_e')=24, M3 ('p1_m3_e')=1");

        // 2. Heterogeneous Asymmetric Durations on ITL, batch=10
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

        // 4. Regime Shift on ITL, batch=15: M2 ('4') degrades 5x at obs>=30
        RunScenario(output, "ITL Regime-Shift (b=15)", () => new IndustrialTransferLine(), 15, gamma,
            durationModel: null, seed: 42,
            overrideFn: (ev, obs) => (obs >= 30 && ev.ToString() == "4") ? 20f : -1f,
            notes: "M2 ('4') degrades 5x at obs>=30");

        // 5. Regime Shift on FMS, batch=10: Lathe ('42') & Mill ('52','54') degrade to 95 at obs>=40
        RunScenario(output, "FMS Regime-Shift (b=10)", () => new FlexibleManufacturingSystem(), 10, gamma,
            durationModel: null, seed: 42,
            overrideFn: (ev, obs) => (obs >= 40 && (ev.ToString() == "42" || ev.ToString() == "52" || ev.ToString() == "54")) ? 95f : -1f,
            notes: "Lathe('42') & Mill('52','54') degrade to 95 at obs>=40");

        // 6. Stochastic Monte Carlo (10 seeds, TruncatedNormal CV=0.35)
        RunStochasticScenario(output, "ITL Stochastic MC10 (b=10)", () => new IndustrialTransferLine(), 10, gamma, 10,
            new TruncatedNormalDurationModel(0.35f, 0.2f, 3.0f));
        RunStochasticScenario(output, "Agv(5) Stochastic MC10 (b=6)", () => new AgvTransferSystem(5, true), 6, gamma, 10,
            new TruncatedNormalDurationModel(0.35f, 0.2f, 3.0f));
        RunStochasticScenario(output, "FMS Stochastic MC10 (b=4)", () => new FlexibleManufacturingSystem(), 4, gamma, 10,
            new TruncatedNormalDurationModel(0.35f, 0.2f, 3.0f));

        // Rate-tracking verification on ITL regime shift (M2 '4' slows 5x: 25->125)
        var itl = new IndustrialTransferLine();
        var itlModel = SctMdpModel.FromSystem(new MonolithicLogicalSystem(itl));
        var beforeShift = SemiMdpTimedSequenceGeneration.RunMonolithic(
            itl, 5,
            new SemiMdpConfig(Gamma: gamma, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
            prebuiltModel: itlModel);
        var afterShift = SemiMdpTimedSequenceGeneration.RunMonolithic(
            itl, 15,
            new SemiMdpConfig(Gamma: gamma, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
            dynamicDurationOverride: (ev, obs) => (obs >= 30 && ev.ToString() == "4") ? 125f : -1f,
            prebuiltModel: itlModel);
        var ev4 = itl.Events.First(e => e.ToString() == "4");
        var ev2 = itl.Events.First(e => e.ToString() == "2");
        output.WriteLine();
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"Regime-shift rate tracking (ITL, ASMDP Dur): nominal lambda('4')={beforeShift.FinalRates[ev4]:F4}, lambda('2')={beforeShift.FinalRates[ev2]:F4} -> after 5x slowdown of '4' (25->125): lambda('4')={afterShift.FinalRates[ev4]:F4}, lambda('2')={afterShift.FinalRates[ev2]:F4} (ratio lambda('2')/lambda('4') = {afterShift.FinalRates[ev2] / afterShift.FinalRates[ev4]:F2}x)"));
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

        var staticMviSol = ModifiedValueIterationSolver.Solve(model, gamma, tolerance: 1e-10);
        var (_, staticMviMk) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(
            problem, batch,
            s =>
            {
                if (!model.TryGetIndex(s, out int idx)) return [];
                return staticMviSol.RankedActions(idx).Select(r => (model.Events[r.EventId], r.Value)).ToArray();
            },
            durationModel, new Random(seed), overrideFn);

        var amdpDur = AdaptiveTimedSequenceGeneration.RunMonolithic(
            problem, batch,
            new AdaptiveMdpConfig(Gamma: gamma, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
            durationModel, new Random(seed), overrideFn, prebuiltModel: model);

        var staticSmdp = SemiMdpTimedSequenceGeneration.RunMonolithic(
            problem, batch,
            new SemiMdpConfig(Gamma: gamma, Adaptive: false),
            durationModel, new Random(seed), overrideFn, prebuiltModel: model);

        var asmdpDur = SemiMdpTimedSequenceGeneration.RunMonolithic(
            problem, batch,
            new SemiMdpConfig(Gamma: gamma, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
            durationModel, new Random(seed), overrideFn, prebuiltModel: model);

        var asmdpHyb = SemiMdpTimedSequenceGeneration.RunMonolithic(
            problem, batch,
            new SemiMdpConfig(Gamma: gamma, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.Hybrid)),
            durationModel, new Random(seed), overrideFn, prebuiltModel: model);

        string staticLagMk = "n/a";
        string adaptLagCell = "n/a";
        if (problem is IModularSchedulingProblem mod && mod.LocalSupervisors.Count > 0)
        {
            var decomp = ModularMdpDecomposition.FromProblem(mod);
            var staticLag = SemiMdpTimedSequenceGeneration.RunModularLagrangian(
                mod, batch,
                new SemiMdpConfig(Gamma: gamma, Adaptive: false, UseModularLagrangian: true),
                durationModel, new Random(seed), overrideFn, prebuiltDecomposition: decomp);
            staticLagMk = string.Create(CultureInfo.InvariantCulture, $"{staticLag.Makespan:0.##}");

            var adaptLag = SemiMdpTimedSequenceGeneration.RunModularLagrangian(
                mod, batch,
                new SemiMdpConfig(Gamma: gamma, Adaptive: true, UseModularLagrangian: true,
                    WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
                durationModel, new Random(seed), overrideFn, prebuiltDecomposition: decomp);
            adaptLagCell = string.Create(CultureInfo.InvariantCulture, $"{adaptLag.Makespan:0.##} ({adaptLag.ReplanCount})");
        }

        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"| {label} | {staticMviMk:0.##} | {amdpDur.Makespan:0.##} | {staticSmdp.Makespan:0.##} | {FormatRun(asmdpDur)} | {FormatRun(asmdpHyb)} | {staticLagMk} | {adaptLagCell} | {notes} |"));
    }

    private static void RunStochasticScenario(
        TextWriter output,
        string label,
        Func<ISchedulingProblem> factory,
        int batch,
        double gamma,
        int episodes,
        IDurationModel durationModel)
    {
        var problem = factory();
        var model = SctMdpModel.FromSystem(new MonolithicLogicalSystem(problem));
        var staticMviSol = ModifiedValueIterationSolver.Solve(model, gamma, tolerance: 1e-10);

        double sumStaticMvi = 0, sumAmdpDur = 0, sumStaticSmdp = 0, sumAsmdpDur = 0, sumAsmdpHyb = 0;
        double sumStaticLag = 0, sumAdaptLag = 0;
        int replansDur = 0, replansHyb = 0, replansLag = 0;
        double durMs = 0, hybMs = 0;
        int coldDur = 0, coldHyb = 0;
        double warmDurSum = 0, warmHybSum = 0;
        int warmDurCnt = 0, warmHybCnt = 0;

        var amdpEst = new AutoregressiveEventWeightEstimator(model.Events, new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma));
        var durEst = new AutoregressiveEventWeightEstimator(model.Events, new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma));
        var hybEst = new AutoregressiveEventWeightEstimator(model.Events, new AdaptiveWeightConfig(Mode: WeightUpdateMode.Hybrid));
        MviSolution? amdpWarm = null;
        SemiMdpSolution? durWarm = null;
        SemiMdpSolution? hybWarm = null;

        ModularMdpDecomposition? decomp = null;
        AutoregressiveEventWeightEstimator? lagEst = null;
        LagrangianSemiMdpSolution? lagWarm = null;
        if (problem is IModularSchedulingProblem mod && mod.LocalSupervisors.Count > 0)
        {
            decomp = ModularMdpDecomposition.FromProblem(mod);
            lagEst = new AutoregressiveEventWeightEstimator(decomp.Events, new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma));
        }

        for (int ep = 0; ep < episodes; ep++)
        {
            int seed = 100 + ep;
            var (_, mkStaticMvi) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(
                problem, batch,
                s =>
                {
                    if (!model.TryGetIndex(s, out int idx)) return [];
                    return staticMviSol.RankedActions(idx).Select(r => (model.Events[r.EventId], r.Value)).ToArray();
                },
                durationModel, new Random(seed));
            sumStaticMvi += mkStaticMvi;

            var amdpRun = AdaptiveTimedSequenceGeneration.RunMonolithic(
                problem, batch,
                new AdaptiveMdpConfig(Gamma: gamma, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
                durationModel, new Random(seed), sharedEstimator: amdpEst, warmStartSolution: amdpWarm, prebuiltModel: model);
            amdpWarm = amdpRun.FinalMonolithicSolution;
            sumAmdpDur += amdpRun.Makespan;

            var staticSmdpRun = SemiMdpTimedSequenceGeneration.RunMonolithic(
                problem, batch,
                new SemiMdpConfig(Gamma: gamma, Adaptive: false),
                durationModel, new Random(seed), prebuiltModel: model);
            sumStaticSmdp += staticSmdpRun.Makespan;

            var durRun = SemiMdpTimedSequenceGeneration.RunMonolithic(
                problem, batch,
                new SemiMdpConfig(Gamma: gamma, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
                durationModel, new Random(seed), sharedEstimator: durEst, warmStartSolution: durWarm, prebuiltModel: model);
            durWarm = durRun.FinalMonolithicSolution;
            sumAsmdpDur += durRun.Makespan;
            replansDur += durRun.ReplanCount;
            durMs += durRun.SolveMilliseconds;
            if (ep == 0) coldDur = durRun.ColdStartIterations;
            if (durRun.ReplanCount > 0) { warmDurSum += durRun.AverageWarmStartIterations; warmDurCnt++; }

            var hybRun = SemiMdpTimedSequenceGeneration.RunMonolithic(
                problem, batch,
                new SemiMdpConfig(Gamma: gamma, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.Hybrid)),
                durationModel, new Random(seed), sharedEstimator: hybEst, warmStartSolution: hybWarm, prebuiltModel: model);
            hybWarm = hybRun.FinalMonolithicSolution;
            sumAsmdpHyb += hybRun.Makespan;
            replansHyb += hybRun.ReplanCount;
            hybMs += hybRun.SolveMilliseconds;
            if (ep == 0) coldHyb = hybRun.ColdStartIterations;
            if (hybRun.ReplanCount > 0) { warmHybSum += hybRun.AverageWarmStartIterations; warmHybCnt++; }

            if (problem is IModularSchedulingProblem modP && decomp is not null && lagEst is not null)
            {
                var staticLagRun = SemiMdpTimedSequenceGeneration.RunModularLagrangian(
                    modP, batch,
                    new SemiMdpConfig(Gamma: gamma, Adaptive: false, UseModularLagrangian: true),
                    durationModel, new Random(seed), prebuiltDecomposition: decomp);
                sumStaticLag += staticLagRun.Makespan;

                var adaptLagRun = SemiMdpTimedSequenceGeneration.RunModularLagrangian(
                    modP, batch,
                    new SemiMdpConfig(Gamma: gamma, Adaptive: true, UseModularLagrangian: true,
                        WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
                    durationModel, new Random(seed), sharedEstimator: lagEst, warmStartSolution: lagWarm, prebuiltDecomposition: decomp);
                lagWarm = adaptLagRun.FinalLagrangianSolution;
                sumAdaptLag += adaptLagRun.Makespan;
                replansLag += adaptLagRun.ReplanCount;
            }
        }

        double avgWarmDur = warmDurCnt > 0 ? warmDurSum / warmDurCnt : 0;
        double avgWarmHyb = warmHybCnt > 0 ? warmHybSum / warmHybCnt : 0;
        string lagStaticCell = decomp is not null ? string.Create(CultureInfo.InvariantCulture, $"{sumStaticLag / episodes:0.##}") : "n/a";
        string lagAdaptCell = decomp is not null ? string.Create(CultureInfo.InvariantCulture, $"{sumAdaptLag / episodes:0.##} ({replansLag})") : "n/a";

        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"| {label} | {sumStaticMvi / episodes:0.##} | {sumAmdpDur / episodes:0.##} | {sumStaticSmdp / episodes:0.##} | {sumAsmdpDur / episodes:0.##} ({replansDur}, {coldDur}->{avgWarmDur:0.#}, {durMs / episodes:0.0} ms) | {sumAsmdpHyb / episodes:0.##} ({replansHyb}, {coldHyb}->{avgWarmHyb:0.#}, {hybMs / episodes:0.0} ms) | {lagStaticCell} | {lagAdaptCell} | Mean over {episodes} MC episodes (CV=0.35) |"));
    }

    private static string FormatRun(SemiMdpRunResult run) =>
        run.ReplanCount > 0
            ? string.Create(CultureInfo.InvariantCulture,
                $"{run.Makespan:0.##} ({run.ReplanCount}, {run.ColdStartIterations}->{run.AverageWarmStartIterations:0.#}, {run.SolveMilliseconds:0.0} ms)")
            : string.Create(CultureInfo.InvariantCulture,
                $"{run.Makespan:0.##} (0, {run.ColdStartIterations}->-, {run.SolveMilliseconds:0.0} ms)");

    private static int ReadInt(string[] args, string flag, int fallback)
    {
        for (int i = 0; i < args.Length - 1; i++)
            if (args[i] == flag && int.TryParse(args[i + 1], NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) && v > 0)
                return v;
        return fallback;
    }

    private static double ReadDouble(string[] args, string flag, double fallback)
    {
        for (int i = 0; i < args.Length - 1; i++)
            if (args[i] == flag && double.TryParse(args[i + 1], NumberStyles.Float, CultureInfo.InvariantCulture, out double v) && v > 0 && v < 1)
                return v;
        return fallback;
    }
}
