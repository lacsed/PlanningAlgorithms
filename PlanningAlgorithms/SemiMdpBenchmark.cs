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
        if (args.Contains("--paper-eval"))
        {
            string? exportMcPath = ReadString(args, "--export-mc");
            RunPaperEval(output, gamma, exportMcPath);
            return 0;
        }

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
            var (staticMviSeq, staticMviMk) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(
                problem,
                batch,
                s =>
                {
                    if (!model.TryGetIndex(s, out int idx)) return [];
                    return staticMviSol.RankedActions(idx).Select(r => (model.Events[r.EventId], r.Value)).ToArray();
                });
            AssertCompleted(staticMviSeq, name + " StaticMVI");

            var amdpDur = AdaptiveTimedSequenceGeneration.RunMonolithic(
                problem, batch,
                new AdaptiveMdpConfig(Gamma: gamma, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
                prebuiltModel: model);
            AssertCompleted(amdpDur.Sequence, name + " AMDPDur");

            var staticSmdp = SemiMdpTimedSequenceGeneration.RunMonolithic(
                problem, batch,
                new SemiMdpConfig(Gamma: gamma, Adaptive: false),
                prebuiltModel: model);
            AssertCompleted(staticSmdp.Sequence, name + " StaticSMDP");

            var asmdpDur = SemiMdpTimedSequenceGeneration.RunMonolithic(
                problem, batch,
                new SemiMdpConfig(Gamma: gamma, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
                prebuiltModel: model);
            AssertCompleted(asmdpDur.Sequence, name + " ASMDPDur");

            var asmdpHyb = SemiMdpTimedSequenceGeneration.RunMonolithic(
                problem, batch,
                new SemiMdpConfig(Gamma: gamma, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.Hybrid)),
                prebuiltModel: model);
            AssertCompleted(asmdpHyb.Sequence, name + " ASMDPHyb");

            string staticLagCell = "n/a";
            string adaptLagCell = "n/a";
            if (problem is IModularSchedulingProblem mod && mod.LocalSupervisors.Count > 0)
            {
                var decomp = ModularMdpDecomposition.FromProblem(mod);
                var staticLag = SemiMdpTimedSequenceGeneration.RunModularLagrangian(
                    mod, batch,
                    new SemiMdpConfig(Gamma: gamma, Adaptive: false, UseModularLagrangian: true),
                    prebuiltDecomposition: decomp);
                AssertCompleted(staticLag.Sequence, name + " StaticLag");
                staticLagCell = string.Create(CultureInfo.InvariantCulture,
                    $"{staticLag.Makespan:0.##} ({staticLag.SolveMilliseconds:0.0} ms)");

                var adaptLag = SemiMdpTimedSequenceGeneration.RunModularLagrangian(
                    mod, batch,
                    new SemiMdpConfig(Gamma: gamma, Adaptive: true, UseModularLagrangian: true,
                        WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
                    prebuiltDecomposition: decomp);
                AssertCompleted(adaptLag.Sequence, name + " AdaptLag");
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
            overrideFn: (ev, obs) => (obs >= 30 && ev.ToString() == "4") ? 125f : -1f,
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
        AssertCompleted(beforeShift.Sequence, "ITL beforeShift");
        var afterShift = SemiMdpTimedSequenceGeneration.RunMonolithic(
            itl, 15,
            new SemiMdpConfig(Gamma: gamma, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
            dynamicDurationOverride: (ev, obs) => (obs >= 30 && ev.ToString() == "4") ? 125f : -1f,
            prebuiltModel: itlModel);
        AssertCompleted(afterShift.Sequence, "ITL afterShift");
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
        var (staticMviSeq, staticMviMk) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(
            problem, batch,
            s =>
            {
                if (!model.TryGetIndex(s, out int idx)) return [];
                return staticMviSol.RankedActions(idx).Select(r => (model.Events[r.EventId], r.Value)).ToArray();
            },
            durationModel, new Random(seed), overrideFn);
        AssertCompleted(staticMviSeq, label + " StaticMVI");

        var amdpDur = AdaptiveTimedSequenceGeneration.RunMonolithic(
            problem, batch,
            new AdaptiveMdpConfig(Gamma: gamma, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
            durationModel, new Random(seed), overrideFn, prebuiltModel: model);
        AssertCompleted(amdpDur.Sequence, label + " AMDPDur");

        var staticSmdp = SemiMdpTimedSequenceGeneration.RunMonolithic(
            problem, batch,
            new SemiMdpConfig(Gamma: gamma, Adaptive: false),
            durationModel, new Random(seed), overrideFn, prebuiltModel: model);
        AssertCompleted(staticSmdp.Sequence, label + " StaticSMDP");

        var asmdpDur = SemiMdpTimedSequenceGeneration.RunMonolithic(
            problem, batch,
            new SemiMdpConfig(Gamma: gamma, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
            durationModel, new Random(seed), overrideFn, prebuiltModel: model);
        AssertCompleted(asmdpDur.Sequence, label + " ASMDPDur");

        var asmdpHyb = SemiMdpTimedSequenceGeneration.RunMonolithic(
            problem, batch,
            new SemiMdpConfig(Gamma: gamma, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.Hybrid)),
            durationModel, new Random(seed), overrideFn, prebuiltModel: model);
        AssertCompleted(asmdpHyb.Sequence, label + " ASMDPHyb");

        string staticLagMk = "n/a";
        string adaptLagCell = "n/a";
        if (problem is IModularSchedulingProblem mod && mod.LocalSupervisors.Count > 0)
        {
            var decomp = ModularMdpDecomposition.FromProblem(mod);
            var staticLag = SemiMdpTimedSequenceGeneration.RunModularLagrangian(
                mod, batch,
                new SemiMdpConfig(Gamma: gamma, Adaptive: false, UseModularLagrangian: true),
                durationModel, new Random(seed), overrideFn, prebuiltDecomposition: decomp);
            AssertCompleted(staticLag.Sequence, label + " StaticLag");
            staticLagMk = string.Create(CultureInfo.InvariantCulture, $"{staticLag.Makespan:0.##}");

            var adaptLag = SemiMdpTimedSequenceGeneration.RunModularLagrangian(
                mod, batch,
                new SemiMdpConfig(Gamma: gamma, Adaptive: true, UseModularLagrangian: true,
                    WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
                durationModel, new Random(seed), overrideFn, prebuiltDecomposition: decomp);
            AssertCompleted(adaptLag.Sequence, label + " AdaptLag");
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
            var (seqStaticMvi, mkStaticMvi) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(
                problem, batch,
                s =>
                {
                    if (!model.TryGetIndex(s, out int idx)) return [];
                    return staticMviSol.RankedActions(idx).Select(r => (model.Events[r.EventId], r.Value)).ToArray();
                },
                durationModel, new Random(seed));
            AssertCompleted(seqStaticMvi, label + " StaticMVI");
            sumStaticMvi += mkStaticMvi;

            var amdpRun = AdaptiveTimedSequenceGeneration.RunMonolithic(
                problem, batch,
                new AdaptiveMdpConfig(Gamma: gamma, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
                durationModel, new Random(seed), sharedEstimator: amdpEst, warmStartSolution: amdpWarm, prebuiltModel: model);
            AssertCompleted(amdpRun.Sequence, label + " AMDPDur");
            amdpWarm = amdpRun.FinalMonolithicSolution;
            sumAmdpDur += amdpRun.Makespan;

            var staticSmdpRun = SemiMdpTimedSequenceGeneration.RunMonolithic(
                problem, batch,
                new SemiMdpConfig(Gamma: gamma, Adaptive: false),
                durationModel, new Random(seed), prebuiltModel: model);
            AssertCompleted(staticSmdpRun.Sequence, label + " StaticSMDP");
            sumStaticSmdp += staticSmdpRun.Makespan;

            var durRun = SemiMdpTimedSequenceGeneration.RunMonolithic(
                problem, batch,
                new SemiMdpConfig(Gamma: gamma, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
                durationModel, new Random(seed), sharedEstimator: durEst, warmStartSolution: durWarm, prebuiltModel: model);
            AssertCompleted(durRun.Sequence, label + " ASMDPDur");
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
            AssertCompleted(hybRun.Sequence, label + " ASMDPHyb");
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
                AssertCompleted(staticLagRun.Sequence, label + " StaticLag");
                sumStaticLag += staticLagRun.Makespan;

                var adaptLagRun = SemiMdpTimedSequenceGeneration.RunModularLagrangian(
                    modP, batch,
                    new SemiMdpConfig(Gamma: gamma, Adaptive: true, UseModularLagrangian: true,
                        WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
                    durationModel, new Random(seed), sharedEstimator: lagEst, warmStartSolution: lagWarm, prebuiltDecomposition: decomp);
                AssertCompleted(adaptLagRun.Sequence, label + " AdaptLag");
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

    private static string? ReadString(string[] args, string flag)
    {
        for (int i = 0; i < args.Length - 1; i++)
            if (args[i] == flag && !string.IsNullOrWhiteSpace(args[i + 1]))
                return args[i + 1];
        return null;
    }

    private static void AssertCompleted(TimedSequence seq, string context)
    {
        if (!seq.Completed)
            throw new InvalidOperationException($"Schedule did not complete for {context}.");
    }

    private static void RunPaperEval(TextWriter output, double gamma, string? exportMcPath = null)
    {
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"=== SMDP Paper Evaluation (gamma = {gamma:0.##}) ==="));
        output.WriteLine();

        // A. Corrected ITL Regime-Shift (b=15, M2 '4': 25 -> 125 at obs >= 30)
        output.WriteLine("--- A. Corrected ITL 5x Slowdown (b=15, M2 '4': 25 -> 125 at obs >= 30) ---");
        RunScenario(output, "ITL Regime-Shift (b=15)", () => new IndustrialTransferLine(), 15, gamma,
            durationModel: null, seed: 42,
            overrideFn: (ev, obs) => (obs >= 30 && ev.ToString() == "4") ? 125f : -1f,
            notes: "M2 ('4') degrades 5x (25->125) at obs>=30");

        var itl = new IndustrialTransferLine();
        var itlModel = SctMdpModel.FromSystem(new MonolithicLogicalSystem(itl));
        var itlShiftDur = SemiMdpTimedSequenceGeneration.RunMonolithic(
            itl, 15,
            new SemiMdpConfig(Gamma: gamma, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
            dynamicDurationOverride: (ev, obs) => (obs >= 30 && ev.ToString() == "4") ? 125f : -1f,
            prebuiltModel: itlModel);
        AssertCompleted(itlShiftDur.Sequence, "ITL Regime-Shift Dur");
        var ev4 = itl.Events.First(e => e.ToString() == "4");
        var ev2 = itl.Events.First(e => e.ToString() == "2");
        double lastPolicyRate4 = itlShiftDur.FinalMonolithicSolution!.UncontrollableRates[Array.IndexOf(itlModel.Events, ev4)];
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"ITL shift details: final est lambda('4')={itlShiftDur.FinalRates[ev4]:F6}, last-solved policy lambda('4')={lastPolicyRate4:F6}, ratio={itlShiftDur.FinalRates[ev2] / itlShiftDur.FinalRates[ev4]:F4}x, replans={itlShiftDur.ReplanCount}"));
        output.WriteLine();

        // B. Factor Ablation on FMS (b=2, 10, Shift b=10) and ParametricFms (b=2, 10)
        output.WriteLine("--- B. Factor Ablation (Nominal Durations + FMS Shift, Completion Asserted) ---");
        output.WriteLine("| Variant | FMS b=2 | FMS b=10 | FMS Shift b=10 | PFMS b=2 | PFMS b=10 |");
        output.WriteLine("|---|---:|---:|---:|---:|---:|");

        var fms = new FlexibleManufacturingSystem();
        var fmsModel = SctMdpModel.FromSystem(new MonolithicLogicalSystem(fms));
        var pfms = new ParametricFms(3, 1, 2, true);
        var pfmsModel = SctMdpModel.FromSystem(new MonolithicLogicalSystem(pfms));

        Func<AbstractEvent, int, float> fmsShiftOv = (ev, obs) =>
            (obs >= 40 && (ev.ToString() == "42" || ev.ToString() == "52" || ev.ToString() == "54")) ? 95f : -1f;

        double RunStaticMvi(ISchedulingProblem p, SctMdpModel m, int b, double g, double tol, double[]? weights = null, double? gc = null, Func<AbstractEvent, int, float>? ov = null)
        {
            var sol = ModifiedValueIterationSolver.Solve(m, g, tolerance: tol, uncontrollableWeights: weights, controllableDiscount: gc);
            var (seq, mk) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(
                p, b, s => m.TryGetIndex(s, out int idx) ? sol.RankedActions(idx).Select(r => (m.Events[r.EventId], r.Value)).ToArray() : [],
                dynamicDurationOverride: ov);
            AssertCompleted(seq, $"StaticMVI {p.GetType().Name} b={b}");
            return mk;
        }

        double[] NominalWeights(ISchedulingProblem p, SctMdpModel m)
        {
            var durs = SemiMdpValueIterationSolver.ExtractNominalDurations(p, m.Events);
            return SemiMdpValueIterationSolver.RatesFromDurations(durs, m.Events.Select(e => !e.IsControllable).ToArray());
        }

        double RunAmdp(ISchedulingProblem p, SctMdpModel m, int b, WeightUpdateMode mode, Func<AbstractEvent, int, float>? ov = null)
        {
            var r = AdaptiveTimedSequenceGeneration.RunMonolithic(
                p, b, new AdaptiveMdpConfig(Gamma: gamma, WeightConfig: new AdaptiveWeightConfig(Mode: mode)),
                dynamicDurationOverride: ov, prebuiltModel: m);
            AssertCompleted(r.Sequence, $"AMDP {mode} {p.GetType().Name} b={b}");
            return r.Makespan;
        }

        double RunSmdp(ISchedulingProblem p, SctMdpModel m, int b, double g, double gc, bool adaptive, WeightUpdateMode mode, double tol = 1e-6, Func<AbstractEvent, int, float>? ov = null)
        {
            var r = SemiMdpTimedSequenceGeneration.RunMonolithic(
                p, b,
                new SemiMdpConfig(Gamma: g, ControllableDiscount: gc, Adaptive: adaptive,
                    WeightConfig: new AdaptiveWeightConfig(Mode: mode), ValueTolerance: tol),
                dynamicDurationOverride: ov, prebuiltModel: m);
            AssertCompleted(r.Sequence, $"SMDP {p.GetType().Name} b={b}");
            return r.Makespan;
        }

        var fmsNomW = NominalWeights(fms, fmsModel);
        var pfmsNomW = NominalWeights(pfms, pfmsModel);

        void AblRow(string name, Func<ISchedulingProblem, SctMdpModel, int, Func<AbstractEvent, int, float>?, double> fn)
        {
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"| {name} | {fn(fms, fmsModel, 2, null):0.##} | {fn(fms, fmsModel, 10, null):0.##} | {fn(fms, fmsModel, 10, fmsShiftOv):0.##} | {fn(pfms, pfmsModel, 2, null):0.##} | {fn(pfms, pfmsModel, 10, null):0.##} |"));
        }

        AblRow("Static MVI (uniform, tol=1e-10)", (p, m, b, ov) => RunStaticMvi(p, m, b, gamma, 1e-10, ov: ov));
        AblRow("Static MVI (uniform, tol=1e-6)", (p, m, b, ov) => RunStaticMvi(p, m, b, gamma, 1e-6, ov: ov));
        AblRow("Static MVI (nominal 1/d weights, gc=0.7)", (p, m, b, ov) => RunStaticMvi(p, m, b, gamma, 1e-10, p == fms ? fmsNomW : pfmsNomW, ov: ov));
        AblRow("Static MVI (nominal 1/d weights, gc=0.9999)", (p, m, b, ov) => RunStaticMvi(p, m, b, gamma, 1e-10, p == fms ? fmsNomW : pfmsNomW, 0.9999, ov));
        AblRow("AMDP Dur (online)", (p, m, b, ov) => RunAmdp(p, m, b, WeightUpdateMode.DurationEwma, ov));
        AblRow("Static SMDP (gc=0.7, g=0.7)", (p, m, b, ov) => RunSmdp(p, m, b, gamma, 0.7, false, WeightUpdateMode.DurationEwma, ov: ov));
        AblRow("Static SMDP (gc=0.9999, g=0.5)", (p, m, b, ov) => RunSmdp(p, m, b, 0.5, 0.9999, false, WeightUpdateMode.DurationEwma, ov: ov));
        AblRow("Static SMDP (gc=0.9999, g=0.7, tol=1e-6)", (p, m, b, ov) => RunSmdp(p, m, b, 0.7, 0.9999, false, WeightUpdateMode.DurationEwma, 1e-6, ov));
        AblRow("Static SMDP (gc=0.9999, g=0.7, tol=1e-10)", (p, m, b, ov) => RunSmdp(p, m, b, 0.7, 0.9999, false, WeightUpdateMode.DurationEwma, 1e-10, ov));
        AblRow("Static SMDP (gc=0.9999, g=0.9)", (p, m, b, ov) => RunSmdp(p, m, b, 0.9, 0.9999, false, WeightUpdateMode.DurationEwma, ov: ov));
        AblRow("ASMDP Race (online)", (p, m, b, ov) => RunSmdp(p, m, b, gamma, 0.9999, true, WeightUpdateMode.CompetingRisksRace, ov: ov));
        AblRow("ASMDP Dur (online)", (p, m, b, ov) => RunSmdp(p, m, b, gamma, 0.9999, true, WeightUpdateMode.DurationEwma, ov: ov));
        AblRow("ASMDP Hyb (online)", (p, m, b, ov) => RunSmdp(p, m, b, gamma, 0.9999, true, WeightUpdateMode.Hybrid, ov: ov));
        output.WriteLine();

        // C. Matched Counterfactual Warm-Start vs Cold-Start Replanning
        output.WriteLine("--- C. Matched Counterfactual Warm-Start vs Cold-Start Replanning ---");
        output.WriteLine("| Scenario | Mode | Replans | Init Cold | Mean Cold Replan | Mean Warm Replan | Matched Red. | Cold Replan ms | Warm Replan ms |");
        output.WriteLine("|---|---|---:|---:|---:|---:|---:|---:|---:|");

        void MatchedWarm(string label, Func<ISchedulingProblem> factory, int b, WeightUpdateMode mode, Func<AbstractEvent, int, float>? ov = null)
        {
            var p = factory();
            var m = SctMdpModel.FromSystem(new MonolithicLogicalSystem(p));
            var cold = SemiMdpTimedSequenceGeneration.RunMonolithic(
                p, b, new SemiMdpConfig(Gamma: gamma, Adaptive: true, UseWarmStart: false, WeightConfig: new AdaptiveWeightConfig(Mode: mode)),
                dynamicDurationOverride: ov, prebuiltModel: m);
            var warm = SemiMdpTimedSequenceGeneration.RunMonolithic(
                p, b, new SemiMdpConfig(Gamma: gamma, Adaptive: true, UseWarmStart: true, WeightConfig: new AdaptiveWeightConfig(Mode: mode)),
                dynamicDurationOverride: ov, prebuiltModel: m);
            AssertCompleted(cold.Sequence, label + " cold");
            AssertCompleted(warm.Sequence, label + " warm");
            bool sameTrace = cold.Sequence.Sequence.Length == warm.Sequence.Sequence.Length && cold.Sequence.Sequence.Zip(warm.Sequence.Sequence).All(p => Equals(p.First, p.Second));
            if (!sameTrace || Math.Abs(cold.Makespan - warm.Makespan) > 1e-9 || cold.ReplanCount != warm.ReplanCount)
                throw new InvalidOperationException($"Matched warm/cold mismatch on {label}");
            double red = cold.AverageWarmStartIterations > 0
                ? 100.0 * (cold.AverageWarmStartIterations - warm.AverageWarmStartIterations) / cold.AverageWarmStartIterations
                : 0.0;
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"| {label} | {mode} | {warm.ReplanCount} | {warm.ColdStartIterations} | {cold.AverageWarmStartIterations:F1} | {warm.AverageWarmStartIterations:F1} | -{red:F1}% | {cold.ReplanMilliseconds:F1} | {warm.ReplanMilliseconds:F1} |"));
        }

        MatchedWarm("FMS (b=10)", () => new FlexibleManufacturingSystem(), 10, WeightUpdateMode.Hybrid);
        MatchedWarm("FMS Regime-Shift (b=10)", () => new FlexibleManufacturingSystem(), 10, WeightUpdateMode.DurationEwma,
            (ev, obs) => (obs >= 40 && (ev.ToString() == "42" || ev.ToString() == "52" || ev.ToString() == "54")) ? 95f : -1f);
        MatchedWarm("ITL Regime-Shift (b=15)", () => new IndustrialTransferLine(), 15, WeightUpdateMode.DurationEwma,
            (ev, obs) => (obs >= 30 && ev.ToString() == "4") ? 125f : -1f);
        MatchedWarm("ITL Hetero (b=10)", () => new IndustrialTransferLine(), 10, WeightUpdateMode.DurationEwma,
            (ev, _) => ev.ToString() switch { "2" => 25f, "4" => 1f, "6" => 15f, "8" => 15f, _ => -1f });
        MatchedWarm("ITL Hetero (b=10)", () => new IndustrialTransferLine(), 10, WeightUpdateMode.Hybrid,
            (ev, _) => ev.ToString() switch { "2" => 25f, "4" => 1f, "6" => 15f, "8" => 15f, _ => -1f });
        MatchedWarm("ParametricFms Hetero (b=10)", () => new ParametricFms(3, 1, 2, true), 10, WeightUpdateMode.DurationEwma,
            (ev, _) => ev.ToString() switch { "p1_m1_e" => 24f, "p1_m3_e" => 1f, _ => -1f });
        MatchedWarm("FourMachine2B (b=10)", () => new FourMachineTwoBufferSystem(), 10, WeightUpdateMode.Hybrid);
        output.WriteLine();

        // D. Independent 30-Seed Monte Carlo Evaluation (fresh estimator & cold start per episode)
        output.WriteLine("--- D. Independent 30-Seed Monte Carlo (Fresh Estimator per Episode, TruncatedNormal sigma=0.35 on [0.2, 3.0]) ---");
        StreamWriter? csvWriter = null;
        if (!string.IsNullOrWhiteSpace(exportMcPath))
        {
            string? dir = Path.GetDirectoryName(Path.GetFullPath(exportMcPath));
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            csvWriter = new StreamWriter(exportMcPath, append: false);
            csvWriter.WriteLine("Scenario,Seed,StaticMVI,StaticWMVI_gc07,StaticWMVI_gc9999,AMDP_Dur,StaticSMDP,ASMDP_Race,ASMDP_Dur,ASMDP_Hyb");
        }
        try
        {
            RunIndependentMc(output, "ITL MC30 (b=10)", () => new IndustrialTransferLine(), 10, gamma, 30, csvWriter);
            RunIndependentMc(output, "Agv(5) MC30 (b=6)", () => new AgvTransferSystem(5, true), 6, gamma, 30, csvWriter);
            RunIndependentMc(output, "FMS MC30 (b=4)", () => new FlexibleManufacturingSystem(), 4, gamma, 30, csvWriter);
        }
        finally
        {
            csvWriter?.Dispose();
        }
    }

    private static void RunIndependentMc(
        TextWriter output,
        string label,
        Func<ISchedulingProblem> factory,
        int batch,
        double gamma,
        int nSeeds,
        StreamWriter? csvWriter = null)
    {
        var problem = factory();
        var model = SctMdpModel.FromSystem(new MonolithicLogicalSystem(problem));
        var dm = new TruncatedNormalDurationModel(0.35f, 0.2f, 3.0f);
        var staticMviSol = ModifiedValueIterationSolver.Solve(model, gamma, tolerance: 1e-10);
        var nomRates = SemiMdpValueIterationSolver.RatesFromDurations(
            SemiMdpValueIterationSolver.ExtractNominalDurations(problem, model.Events), model.Events.Select(e => !e.IsControllable).ToArray());
        var staticWeightedMviSol = ModifiedValueIterationSolver.Solve(model, gamma, tolerance: 1e-10, uncontrollableWeights: nomRates);
        var staticWeightedMviGc9999Sol = ModifiedValueIterationSolver.Solve(model, gamma, tolerance: 1e-10, uncontrollableWeights: nomRates, controllableDiscount: 0.9999);

        string[] names = ["Static MVI", "Static W-MVI (gc=0.7)", "Static W-MVI (gc=0.9999)", "AMDP Dur", "Static SMDP", "ASMDP Race", "ASMDP Dur", "ASMDP Hyb"];
        var vals = names.Select(_ => new double[nSeeds]).ToArray();

        for (int i = 0; i < nSeeds; i++)
        {
            int seed = 100 + i;

            var (s0, m0) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(
                problem, batch, s => model.TryGetIndex(s, out int idx) ? staticMviSol.RankedActions(idx).Select(r => (model.Events[r.EventId], r.Value)).ToArray() : [],
                dm, new Random(seed));
            AssertCompleted(s0, $"{label} StaticMVI s={seed}");
            vals[0][i] = m0;

            var (s1, m1) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(
                problem, batch, s => model.TryGetIndex(s, out int idx) ? staticWeightedMviSol.RankedActions(idx).Select(r => (model.Events[r.EventId], r.Value)).ToArray() : [],
                dm, new Random(seed));
            AssertCompleted(s1, $"{label} StaticWMVI s={seed}");
            vals[1][i] = m1;

            var (s2, m2) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(
                problem, batch, s => model.TryGetIndex(s, out int idx) ? staticWeightedMviGc9999Sol.RankedActions(idx).Select(r => (model.Events[r.EventId], r.Value)).ToArray() : [],
                dm, new Random(seed));
            AssertCompleted(s2, $"{label} StaticWMVI_gc9999 s={seed}");
            vals[2][i] = m2;

            var r3 = AdaptiveTimedSequenceGeneration.RunMonolithic(
                problem, batch, new AdaptiveMdpConfig(Gamma: gamma, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
                dm, new Random(seed), prebuiltModel: model);
            AssertCompleted(r3.Sequence, $"{label} AMDP s={seed}");
            vals[3][i] = r3.Makespan;

            var r4 = SemiMdpTimedSequenceGeneration.RunMonolithic(
                problem, batch, new SemiMdpConfig(Gamma: gamma, Adaptive: false),
                dm, new Random(seed), prebuiltModel: model);
            AssertCompleted(r4.Sequence, $"{label} StaticSMDP s={seed}");
            vals[4][i] = r4.Makespan;

            var r5 = SemiMdpTimedSequenceGeneration.RunMonolithic(
                problem, batch, new SemiMdpConfig(Gamma: gamma, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.CompetingRisksRace)),
                dm, new Random(seed), prebuiltModel: model);
            AssertCompleted(r5.Sequence, $"{label} ASMDPRace s={seed}");
            vals[5][i] = r5.Makespan;

            var r6 = SemiMdpTimedSequenceGeneration.RunMonolithic(
                problem, batch, new SemiMdpConfig(Gamma: gamma, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
                dm, new Random(seed), prebuiltModel: model);
            AssertCompleted(r6.Sequence, $"{label} ASMDPDur s={seed}");
            vals[6][i] = r6.Makespan;

            var r7 = SemiMdpTimedSequenceGeneration.RunMonolithic(
                problem, batch, new SemiMdpConfig(Gamma: gamma, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.Hybrid)),
                dm, new Random(seed), prebuiltModel: model);
            AssertCompleted(r7.Sequence, $"{label} ASMDPHyb s={seed}");
            vals[7][i] = r7.Makespan;

            if (csvWriter is not null)
            {
                csvWriter.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"{label},{seed},{vals[0][i]:F6},{vals[1][i]:F6},{vals[2][i]:F6},{vals[3][i]:F6},{vals[4][i]:F6},{vals[5][i]:F6},{vals[6][i]:F6},{vals[7][i]:F6}"));
            }
        }

        output.WriteLine($"### {label} (n={nSeeds}, all {nSeeds}/{nSeeds} completed)");
        output.WriteLine("| Method | Mean +- SD | W/T/L vs MVI | Paired Diff (95% t-CI) | Sign-Test p |");
        output.WriteLine("|---|---:|---:|---:|---:|");

        // t_{0.975, 29} = 2.04523
        const double tCrit = 2.04523;
        for (int m = 0; m < names.Length; m++)
        {
            double mean = vals[m].Average();
            double sd = Math.Sqrt(vals[m].Sum(v => (v - mean) * (v - mean)) / (nSeeds - 1));
            if (m == 0)
            {
                output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"| {names[m]} | {mean:F2} +- {sd:F2} | --- | --- | --- |"));
                continue;
            }
            int wins = 0, ties = 0, losses = 0;
            var diffs = new double[nSeeds];
            for (int i = 0; i < nSeeds; i++)
            {
                diffs[i] = vals[m][i] - vals[0][i];
                if (diffs[i] < -1e-6) wins++;
                else if (diffs[i] > 1e-6) losses++;
                else ties++;
            }
            double dMean = diffs.Average();
            double dSd = Math.Sqrt(diffs.Sum(d => (d - dMean) * (d - dMean)) / (nSeeds - 1));
            double half = tCrit * dSd / Math.Sqrt(nSeeds);
            double pSign = TwoSidedSignTestP(wins, losses);
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"| {names[m]} | {mean:F2} +- {sd:F2} | {wins}/{ties}/{losses} | {dMean:+0.00;-0.00;0.00} [{dMean - half:+0.00;-0.00;0.00}, {dMean + half:+0.00;-0.00;0.00}] | {pSign:F4} |"));
        }
        {
            int wins = 0, ties = 0, losses = 0;
            var diffs = new double[nSeeds];
            for (int i = 0; i < nSeeds; i++)
            {
                diffs[i] = vals[4][i] - vals[2][i];
                if (diffs[i] < -1e-6) wins++;
                else if (diffs[i] > 1e-6) losses++;
                else ties++;
            }
            double dMean = diffs.Average();
            double dSd = Math.Sqrt(diffs.Sum(d => (d - dMean) * (d - dMean)) / (nSeeds - 1));
            double half = tCrit * dSd / Math.Sqrt(nSeeds);
            double pSign = TwoSidedSignTestP(wins, losses);
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"Paired Static SMDP - Static W-MVI (gc=0.9999): {dMean:+0.00;-0.00;0.00} [{dMean - half:+0.00;-0.00;0.00}, {dMean + half:+0.00;-0.00;0.00}], W/T/L={wins}/{ties}/{losses}, sign p={pSign:F4}"));
        }
        output.WriteLine();
    }

    private static double TwoSidedSignTestP(int wins, int losses)
    {
        int n = wins + losses;
        if (n == 0) return 1.0;
        int k = Math.Min(wins, losses);
        double tail = 0;
        for (int i = 0; i <= k; i++)
            tail += BinomialCoeff(n, i) * Math.Pow(0.5, n);
        return Math.Min(1.0, 2.0 * tail);
    }

    private static double BinomialCoeff(int n, int k)
    {
        double c = 1.0;
        for (int i = 1; i <= k; i++)
            c = c * (n - k + i) / i;
        return c;
    }
}
