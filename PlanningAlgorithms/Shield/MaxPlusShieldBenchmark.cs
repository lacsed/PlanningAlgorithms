using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using PlanningAlgorithms.Mdp;
using PlanningDES;
using PlanningDES.Problems;
using UltraDES;

namespace PlanningAlgorithms.Shield;

/// <summary>
/// Full empirical evaluation suite for the coupled 16-slot <c>UltraDES.MaxPlus.Shielding</c> adapter:
/// - Nominal sanity check (b = 2, 4, 10 -> 429, 743, 1685 with 0% interventions)
/// - Experiment (a): MC30 (b = 4, b = 10) across strong, weak, and adversarial policies, eps-sweep, Sidak Q90/Q95/Q99, T5c
/// - Experiment (c): Strong regime shifts (Robot/Mill 1.5x, 2x, 2.5x) & breakdowns (+80/+115/+150 s) with T4 two-threshold shielding
/// - Experiment (b): Shield inside tabular Q-learning training from episode 0 (100 episodes x 5 seeds on stochastic FMS b=2)
/// </summary>
internal static class MaxPlusShieldBenchmark
{
    private const double Gamma = 0.7;
    private const double TCrit29 = 2.04523; // t_{0.975, 29}

    public static int Run(string[] args, TextWriter output)
    {
        string outDir = ReadString(args, "--out-dir") ?? "/workspace/maxplus_shield";
        Directory.CreateDirectory(outDir);
        bool runA = args.Contains("--exp-a") || (!args.Contains("--exp-b") && !args.Contains("--exp-c"));
        bool runC = args.Contains("--exp-c") || (!args.Contains("--exp-a") && !args.Contains("--exp-b"));
        bool runB = args.Contains("--exp-b") || (!args.Contains("--exp-a") && !args.Contains("--exp-c"));

        var fms = new FlexibleManufacturingSystem();
        var model = SctMdpModel.FromSystem(new MonolithicLogicalSystem(fms));

        output.WriteLine("=== Coupled 16-Slot Max-Plus Sustainable-Rate Shield Benchmark (LACSED FMS) ===");
        output.WriteLine();

        // 1. Formal UltraDES verification
        var ver = FmsMaxPlusModel.VerifySupervisors(fms);
        output.WriteLine("## 1. Formal UltraDES Supervisor Verification (FMS)");
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"- Monolithic Supervisor: {ver.MonolithicStates} states, {ver.MonolithicTransitions} transitions, {ver.MonolithicTrimStates} trim states, {ver.MonolithicMarkedStates} marked -> Nonblocking = {ver.MonolithicIsNonblocking}"));
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"- Modular Local Supervisors ({ver.LocalSupervisorCount}): sizes = [{string.Join(", ", ver.LocalStatesCounts)}], all nonblocking = {ver.LocalIsNonblocking.All(x => x)}, DFA.IsConflicting = {ver.LocalsAreConflicting}"));
        output.WriteLine();

#if HAS_ULTRADES_MAXPLUS
        var coupled = FmsFormalShieldFactory.BuildCoupledFmsReference(fms, model);
        double[] epsilons = [0.0, 0.025, 0.05, 0.10, 0.20];
        var nomCerts = epsilons.Select(eps => (
            Eps: eps,
            Label: string.Create(CultureInfo.InvariantCulture, $"Coupled eps={100.0 * eps:0.#}%"),
            Cert: FmsFormalShieldFactory.BuildCoupledNominalCertificate(coupled, eps)
        )).ToArray();

        var sidakB4 = new[] { 0.90, 0.95, 0.99 }.Select(c => (
            Conf: c,
            Label: string.Create(CultureInfo.InvariantCulture, $"Sidak Q{100.0 * c:0} (b=4)"),
            Cert: FmsFormalShieldFactory.BuildCoupledSidakCertificate(coupled, 4, c)
        )).ToArray();
        var t5cB4 = FmsFormalShieldFactory.BuildCoupledSidakCertificate(coupled, 4, 0.95, horizonOpsOverride: 4 * 13);

        var sidakB10 = new[] { 0.90, 0.95, 0.99 }.Select(c => (
            Conf: c,
            Label: string.Create(CultureInfo.InvariantCulture, $"Sidak Q{100.0 * c:0} (b=10)"),
            Cert: FmsFormalShieldFactory.BuildCoupledSidakCertificate(coupled, 10, c)
        )).ToArray();
        var t5cB10 = FmsFormalShieldFactory.BuildCoupledSidakCertificate(coupled, 10, 0.95, horizonOpsOverride: 10 * 13);

        output.WriteLine("## 2. Coupled 16-Slot Certificates (Karp T* = 157.0 s/batch, WithTransientOffset + AllowExcessNonIncreasingRecovery)");
        output.WriteLine("| Certificate | Scale | Cert T_c (s/batch) | Offset W (s) | Rate 1/T_c (b/s) | Horizon Ops |");
        output.WriteLine("|---|---:|---:|---:|---:|---:|");
        void PrintCert(string name, UltraDES.MaxPlus.Shielding.SustainableRateCertificate c) =>
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"| {name} | {c.CertifiedDurationFactor:F4} | {c.CertifiedPeriod:F2} | {c.EnvelopeOffset:F2} | {c.GuaranteedRate:F5} | {(c.HorizonOperations.HasValue ? c.HorizonOperations.Value.ToString(CultureInfo.InvariantCulture) : "inf")} |"));
        foreach (var item in nomCerts) PrintCert(item.Label, item.Cert);
        foreach (var item in sidakB4) PrintCert(item.Label, item.Cert);
        PrintCert("T5c Q95 (b=4, 52 near-crit ops)", t5cB4);
        foreach (var item in sidakB10) PrintCert(item.Label, item.Cert);
        PrintCert("T5c Q95 (b=10, 130 near-crit ops)", t5cB10);
        output.WriteLine();

        // Precompute policies
        var nomDurs = SemiMdpValueIterationSolver.ExtractNominalDurations(fms, model.Events);
        var isUnctrl = model.Events.Select(e => !e.IsControllable).ToArray();
        var nomRates = SemiMdpValueIterationSolver.RatesFromDurations(nomDurs, isUnctrl);
        var staticMviSol = ModifiedValueIterationSolver.Solve(model, Gamma, tolerance: 1e-10);
        var earlyRlMviSol = ModifiedValueIterationSolver.Solve(model, Gamma, tolerance: 1e-10, maxIterations: 3);
        var staticWmvi9999Sol = ModifiedValueIterationSolver.Solve(model, Gamma, tolerance: 1e-10,
            uncontrollableWeights: nomRates, controllableDiscount: 0.9999);
        double beta = SemiMdpValueIterationSolver.CalibrateBeta(nomDurs, isUnctrl, Gamma);
        var staticSmdpSol = SemiMdpValueIterationSolver.Solve(model, nomRates, beta, tolerance: 1e-10);

        Func<AbstractState, IReadOnlyList<(AbstractEvent Event, double Value)>> RankMvi(MviSolution sol) =>
            s => model.TryGetIndex(s, out int idx)
                ? sol.RankedActions(idx).Select(r => (model.Events[r.EventId], r.Value)).ToArray()
                : [];

        Func<AbstractState, IReadOnlyList<(AbstractEvent Event, double Value)>> RankSmdp(SemiMdpSolution sol) =>
            s => model.TryGetIndex(s, out int idx)
                ? sol.RankedActions(idx).Select(r => (model.Events[r.EventId], r.Value)).ToArray()
                : [];

        // Adversarial policy: picks the WORST-Q controllable event from the converged SMDP value function
        Func<AbstractState, IReadOnlyList<(AbstractEvent Event, double Value)>> RankAdversarialWorstQ() =>
            s =>
            {
                if (!model.TryGetIndex(s, out int idx)) return [];
                return staticSmdpSol.RankedActions(idx)
                    .Where(r => model.Events[r.EventId].IsControllable)
                    .OrderBy(r => r.Value)
                    .ThenByDescending(r => model.Events[r.EventId].ToString(), StringComparer.Ordinal)
                    .Select(r => (model.Events[r.EventId], -r.Value))
                    .ToArray();
            };

        var table = fms.Transitions;
        Func<AbstractState, IReadOnlyList<(AbstractEvent Event, double Value)>> RankFifo() =>
            s => !table.TryGetValue(s, out var row) ? [] :
                row.Keys.Where(e => e.IsControllable)
                    .OrderBy(e => int.TryParse(e.ToString(), out int n) ? n : int.MaxValue)
                    .Select((e, i) => (e, (double)(1000 - i))).ToArray();

        Func<AbstractState, IReadOnlyList<(AbstractEvent Event, double Value)>> RankRandom(Random polRng) =>
            s =>
            {
                if (!table.TryGetValue(s, out var row)) return [];
                var ctrls = row.Keys.Where(e => e.IsControllable).ToArray();
                var scored = new (AbstractEvent, double)[ctrls.Length];
                for (int i = 0; i < ctrls.Length; i++) scored[i] = (ctrls[i], polRng.NextDouble());
                Array.Sort(scored, (a, b) => b.Item2.CompareTo(a.Item2));
                return scored;
            };

        // Nominal sanity check (b = 2, 4, 10 -> 429, 743, 1685 with 0% interventions)
        output.WriteLine("## 3. Nominal Sanity Check (Static SMDP, Coupled 16-Slot Model, b = 2, 4, 10)");
        output.WriteLine("| Batch | Unshielded Mk | Coupled eps=0% Mk | Interv. % | Viol. % | Coupled eps=5% Mk | Coupled eps=10% Mk |");
        output.WriteLine("|---:|---:|---:|---:|---:|---:|---:|");
        foreach (int b in new[] { 2, 4, 10 })
        {
            var (_, uMk) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankSmdp(staticSmdpSol));
            var m0 = new ShieldRunMetrics();
            var (_, s0) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankSmdp(staticSmdpSol),
                shield: FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, nomCerts[0].Cert, b), shieldMetrics: m0);
            var (_, s5) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankSmdp(staticSmdpSol),
                shield: FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, nomCerts[2].Cert, b));
            var (_, s10) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankSmdp(staticSmdpSol),
                shield: FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, nomCerts[3].Cert, b));
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"| {b} | {uMk:F2} | {s0:F2} | {100.0 * m0.InterventionRate:F2}% | {100.0 * m0.ViolationRate:F2}% | {s5:F2} | {s10:F2} |"));
        }
        output.WriteLine();

        var policies = new (string Name, bool IsSlowAdaptive, Func<int, int, IDurationModel?, Random?, Func<AbstractEvent, int, float>?, IShield?, ShieldRunMetrics?, (TimedSequence Seq, double Mk)> Run)[]
        {
            ("Static W-MVI (gc=0.9999)", false, (b, _, dm, rng, ov, sh, met) =>
                AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankMvi(staticWmvi9999Sol), dm, rng, ov, shield: sh, shieldMetrics: met)),
            ("Static MVI", false, (b, _, dm, rng, ov, sh, met) =>
                AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankMvi(staticMviSol), dm, rng, ov, shield: sh, shieldMetrics: met)),
            ("Static SMDP", false, (b, _, dm, rng, ov, sh, met) =>
                AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankSmdp(staticSmdpSol), dm, rng, ov, shield: sh, shieldMetrics: met)),
            ("ASMDP Dur", true, (b, _, dm, rng, ov, sh, met) =>
            {
                var r = SemiMdpTimedSequenceGeneration.RunMonolithic(fms, b,
                    new SemiMdpConfig(Gamma: Gamma, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
                    dm, rng, ov, prebuiltModel: model, warmStartSolution: staticSmdpSol, shield: sh, shieldMetrics: met);
                return (r.Sequence, r.Makespan);
            }),
            ("ASMDP Hyb", true, (b, _, dm, rng, ov, sh, met) =>
            {
                var r = SemiMdpTimedSequenceGeneration.RunMonolithic(fms, b,
                    new SemiMdpConfig(Gamma: Gamma, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.Hybrid)),
                    dm, rng, ov, prebuiltModel: model, warmStartSolution: staticSmdpSol, shield: sh, shieldMetrics: met);
                return (r.Sequence, r.Makespan);
            }),
            ("FIFO (Weak)", false, (b, _, dm, rng, ov, sh, met) =>
                AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankFifo(), dm, rng, ov, shield: sh, shieldMetrics: met)),
            ("Random Uniform (Weak)", false, (b, polSeed, dm, rng, ov, sh, met) =>
                AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankRandom(new Random(polSeed)), dm, rng, ov, shield: sh, shieldMetrics: met)),
            ("Early-RL MVI-3iter (Weak)", false, (b, _, dm, rng, ov, sh, met) =>
                AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankMvi(earlyRlMviSol), dm, rng, ov, shield: sh, shieldMetrics: met)),
            ("Adversarial Worst-Q", false, (b, _, dm, rng, ov, sh, met) =>
                AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankAdversarialWorstQ(), dm, rng, ov, shield: sh, shieldMetrics: met))
        };

        // Experiment (a): MC30 b=4 and b=10
        if (runA)
        {
            using var csvA = new StreamWriter(Path.Combine(outDir, "exp_a_mc30.csv"), append: false);
            csvA.WriteLine("Batch,ShieldConfig,Policy,Seed,Makespan,Throughput,Completed,InterventionRate,ViolationRate,NoProgressCount,Recoveries,DecisionMs");

            var b4Configs = new List<(string Label, bool RunOnSlow, Func<IShield?> Factory)> { ("Unshielded", true, () => null) };
            foreach (var item in nomCerts)
                b4Configs.Add((item.Label, item.Eps is 0.0 or 0.05 or 0.10,
                    () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, item.Cert, 4)));
            foreach (var item in sidakB4)
                b4Configs.Add((item.Label, item.Conf == 0.95,
                    () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, item.Cert, 4)));
            b4Configs.Add(("T5c Q95 (b=4)", false,
                () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, t5cB4, 4)));

            RunMc30Section(output, "Exp (a) — MC30 (b = 4)", policies, batch: 4, nSeeds: 30, b4Configs, csvA);

            var b10Configs = new List<(string Label, bool RunOnSlow, Func<IShield?> Factory)> { ("Unshielded", true, () => null) };
            foreach (var item in nomCerts)
                b10Configs.Add((item.Label, item.Eps is 0.0 or 0.05 or 0.10,
                    () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, item.Cert, 10)));
            foreach (var item in sidakB10)
                b10Configs.Add((item.Label, item.Conf == 0.95,
                    () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, item.Cert, 10)));
            b10Configs.Add(("T5c Q95 (b=10)", false,
                () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, t5cB10, 10)));

            RunMc30Section(output, "Exp (a) — MC30 (b = 10)", policies, batch: 10, nSeeds: 30, b10Configs, csvA);
        }

        // Experiment (c): Strong Regime Shifts & Machine Breakdowns (b = 10) with T4 Two-Threshold Shielding
        if (runC)
        {
            using var csvC = new StreamWriter(Path.Combine(outDir, "exp_c_regimes.csv"), append: false);
            csvC.WriteLine("Scenario,Mode,ShieldConfig,Policy,Seed,Makespan,Throughput,Completed,InterventionRate,ViolationRate,NoProgressCount");

            var t4Split05 = FmsFormalShieldFactory.BuildCoupledNominalCertificate(coupled, 0.05, testSlack: 0.0, claimSlack: 0.5);
            var t4Split10 = FmsFormalShieldFactory.BuildCoupledNominalCertificate(coupled, 0.05, testSlack: 0.0, claimSlack: 1.0);
            var regimeShields = new (string Label, Func<IShield?> Factory)[]
            {
                ("Unshielded", () => null),
                ("Coupled eps=5% (Single)", () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, nomCerts[2].Cert, 10)),
                ("T4 Split (k_t=0, k_c=0.5)", () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, t4Split05, 10)),
                ("T4 Split (k_t=0, k_c=1.0)", () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, t4Split10, 10)),
                ("Sidak Q95 (b=10)", () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, sidakB10[1].Cert, 10))
            };

            var regimePolicies = policies.Where(p => p.Name is "Static W-MVI (gc=0.9999)" or "Static SMDP" or "ASMDP Dur" or "FIFO (Weak)" or "Adversarial Worst-Q").ToArray();
            RunExpCSection(output, fms, regimePolicies, regimeShields, csvC);
        }

        // Experiment (b): Shield inside Tabular Q-Learning Training from Episode 0 (b = 2, 100 episodes x 5 seeds)
        if (runB)
        {
            using var csvB = new StreamWriter(Path.Combine(outDir, "exp_b_rl_training.csv"), append: false);
            csvB.WriteLine("ShieldConfig,TrainSeed,Episode,Makespan,Completed,InterventionRate,ViolationRate,NoProgressCount");

            var nomB2Eps5 = FmsFormalShieldFactory.BuildCoupledNominalCertificate(coupled, 0.05);
            var sidakB2Q95 = FmsFormalShieldFactory.BuildCoupledSidakCertificate(coupled, 2, 0.95);
            RunExpBTabularQLearning(output, fms, model, coupled, nomB2Eps5, sidakB2Q95, csvB);
        }
#endif
        return 0;
    }

    private static void RunMc30Section(
        TextWriter output,
        string title,
        (string Name, bool IsSlowAdaptive, Func<int, int, IDurationModel?, Random?, Func<AbstractEvent, int, float>?, IShield?, ShieldRunMetrics?, (TimedSequence Seq, double Mk)> Run)[] policies,
        int batch,
        int nSeeds,
        IReadOnlyList<(string Label, bool RunOnSlow, Func<IShield?> Factory)> configs,
        StreamWriter csv)
    {
        var dm = new TruncatedNormalDurationModel(0.35f, 0.2f, 3.0f);
        output.WriteLine($"## {title} (n = {nSeeds}, seeds 100..{100 + nSeeds - 1}, TruncatedNormal CV=0.35 on [0.2, 3.0])");
        output.WriteLine("| Policy | Shield Config | Makespan (Mean +- SD) | CVaR95 | Throughput (b/s) | Interv. % | Viol. % | Blk/NoProg | Paired Diff vs Same Policy Unshielded (95% t-CI) | W/T/L | Sign p |");
        output.WriteLine("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");

        foreach (var (pName, isSlow, run) in policies)
        {
            double[]? unshieldedMks = null;
            foreach (var (cfgLabel, runOnSlow, shieldFactory) in configs)
            {
                if (isSlow && !runOnSlow) continue;
                bool isShielded = cfgLabel != "Unshielded";

                var mks = new double[nSeeds];
                var intervs = new double[nSeeds];
                var viols = new double[nSeeds];
                var noProgs = new int[nSeeds];
                var recs = new int[nSeeds];
                var decMs = new double[nSeeds];
                var completed = new bool[nSeeds];

                Parallel.For(0, nSeeds, i =>
                {
                    int durSeed = 100 + i;
                    int polSeed = 1000 + i;
                    IShield? shield = shieldFactory();
                    ShieldRunMetrics? metrics = isShielded ? new ShieldRunMetrics() : null;
                    var (seq, mk) = run(batch, polSeed, dm, new Random(durSeed), null, shield, metrics);
                    completed[i] = seq.Completed;
                    mks[i] = mk;
                    if (metrics is not null)
                    {
                        intervs[i] = metrics.InterventionRate;
                        viols[i] = metrics.ViolationRate;
                        noProgs[i] = metrics.NoProgressRejections;
                        decMs[i] = metrics.TotalDecisionMilliseconds;
                    }
#if HAS_ULTRADES_MAXPLUS
                    if (shield is UltraDesMaxPlusShieldAdapter ad) recs[i] = ad.RecoveryCount;
#endif
                });

                for (int i = 0; i < nSeeds; i++)
                {
                    csv.WriteLine(string.Create(CultureInfo.InvariantCulture,
                        $"{batch},{cfgLabel},{pName},{100 + i},{mks[i]:F6},{batch / mks[i]:F8},{completed[i]},{intervs[i]:F6},{viols[i]:F6},{noProgs[i]},{recs[i]},{decMs[i]:F4}"));
                }

                if (!isShielded) unshieldedMks = mks;

                int blocks = completed.Count(c => !c);
                int totalNoProg = noProgs.Sum();
                double mean = mks.Average();
                double sd = Math.Sqrt(mks.Sum(v => (v - mean) * (v - mean)) / (nSeeds - 1));
                double cvar95 = ComputeCVaR(mks, 0.95);
                double meanThroughput = mks.Average(v => batch / v);
                string intervStr = isShielded ? string.Create(CultureInfo.InvariantCulture, $"{100.0 * intervs.Average():F2}%") : "-";
                string violStr = isShielded ? string.Create(CultureInfo.InvariantCulture, $"{100.0 * viols.Average():F2}%") : "-";

                string diffStr = "baseline", wtlStr = "-", pStr = "-";
                if (isShielded && unshieldedMks is not null)
                {
                    int wins = 0, ties = 0, losses = 0;
                    var diffs = new double[nSeeds];
                    for (int i = 0; i < nSeeds; i++)
                    {
                        diffs[i] = mks[i] - unshieldedMks[i];
                        if (diffs[i] < -1e-6) wins++;
                        else if (diffs[i] > 1e-6) losses++;
                        else ties++;
                    }
                    double dMean = diffs.Average();
                    double dSd = Math.Sqrt(diffs.Sum(d => (d - dMean) * (d - dMean)) / (nSeeds - 1));
                    double half = TCrit29 * dSd / Math.Sqrt(nSeeds);
                    double pSign = TwoSidedSignTestP(wins, losses);
                    diffStr = string.Create(CultureInfo.InvariantCulture,
                        $"{dMean:+0.00;-0.00;0.00} [{dMean - half:+0.00;-0.00;0.00}, {dMean + half:+0.00;-0.00;0.00}]");
                    wtlStr = $"{wins}/{ties}/{losses}";
                    pStr = string.Create(CultureInfo.InvariantCulture, $"{pSign:F4}");
                }

                output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"| {pName} | {cfgLabel} | {mean:F2} +- {sd:F2} | {cvar95:F2} | {meanThroughput:F5} | {intervStr} | {violStr} | {blocks}/{totalNoProg} | {diffStr} | {wtlStr} | {pStr} |"));
            }
        }
        output.WriteLine();
    }

    private static void RunExpCSection(
        TextWriter output,
        FlexibleManufacturingSystem fms,
        (string Name, bool IsSlowAdaptive, Func<int, int, IDurationModel?, Random?, Func<AbstractEvent, int, float>?, IShield?, ShieldRunMetrics?, (TimedSequence Seq, double Mk)> Run)[] policies,
        (string Label, Func<IShield?> Factory)[] shields,
        StreamWriter csv)
    {
        var nomDurs = fms.InitialScheduler.TimeTable
            .SelectMany(kv => kv.Value)
            .GroupBy(pair => pair.Item1.ToString() ?? string.Empty)
            .ToDictionary(g => g.Key, g => g.First().Item2, StringComparer.Ordinal);

        Func<AbstractEvent, int, float> Slowdown(string[] endLabels, float mult) =>
            (ev, obs) => (obs >= 44 && endLabels.Contains(ev.ToString()) && nomDurs.TryGetValue(ev.ToString() ?? "", out float d))
                ? d * mult : -1f;

        Func<AbstractEvent, int, float> Breakdown(string endLabel, float extraSeconds)
        {
            return (ev, obs) => (obs >= 44 && obs < 55 && ev.ToString() == endLabel && nomDurs.TryGetValue(endLabel, out float d))
                ? d + extraSeconds : -1f;
        }

        string[] robotEnds = ["32", "34", "36", "38", "30"];
        string[] millEnds = ["52", "54"];
        var scenarios = new (string Name, Func<AbstractEvent, int, float> Override)[]
        {
            ("Robot 1.5x (b2+)", Slowdown(robotEnds, 1.5f)),
            ("Robot 2.0x (b2+)", Slowdown(robotEnds, 2.0f)),
            ("Robot 2.5x (b2+)", Slowdown(robotEnds, 2.5f)),
            ("Mill 1.5x (b2+)", Slowdown(millEnds, 1.5f)),
            ("Mill 2.0x (b2+)", Slowdown(millEnds, 2.0f)),
            ("Mill 2.5x (b2+)", Slowdown(millEnds, 2.5f)),
            ("Robot Breakdown +80s", Breakdown("32", 80f)),
            ("Robot Breakdown +115s", Breakdown("32", 115f)),
            ("Robot Breakdown +150s", Breakdown("32", 150f))
        };

        output.WriteLine("## Exp (c) — Strong Regime Shifts & Machine Breakdowns (b = 10, T4 Two-Threshold Shielding)");
        output.WriteLine("| Scenario | Policy | Shield Config | Makespan | Throughput (b/s) | Interv. % | Viol. % | Blk/NoProg | Delta vs Unshielded |");
        output.WriteLine("|---|---|---|---:|---:|---:|---:|---:|---:|");

        foreach (var (sName, ov) in scenarios)
        {
            foreach (var (pName, _, run) in policies)
            {
                double uMk = 0;
                foreach (var (cfgLabel, factory) in shields)
                {
                    bool isShielded = cfgLabel != "Unshielded";
                    var sh = factory();
                    var met = isShielded ? new ShieldRunMetrics() : null;
                    var (seq, mk) = run(10, 1000, null, new Random(42), ov, sh, met);
                    if (!isShielded) uMk = mk;
                    int blk = seq.Completed ? 0 : 1;
                    int np = met?.NoProgressRejections ?? 0;
                    string iStr = isShielded ? string.Create(CultureInfo.InvariantCulture, $"{100.0 * (met?.InterventionRate ?? 0):F2}%") : "-";
                    string vStr = isShielded ? string.Create(CultureInfo.InvariantCulture, $"{100.0 * (met?.ViolationRate ?? 0):F2}%") : "-";
                    string dStr = isShielded ? string.Create(CultureInfo.InvariantCulture, $"{mk - uMk:+0.00;-0.00;0.00}") : "baseline";
                    output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                        $"| {sName} | {pName} | {cfgLabel} | {mk:F2} | {10.0 / mk:F5} | {iStr} | {vStr} | {blk}/{np} | {dStr} |"));
                    csv.WriteLine(string.Create(CultureInfo.InvariantCulture,
                        $"{sName},Det,{cfgLabel},{pName},42,{mk:F6},{10.0 / mk:F8},{seq.Completed},{met?.InterventionRate ?? 0:F6},{met?.ViolationRate ?? 0:F6},{np}"));
                }
            }
        }
        output.WriteLine();
    }

#if HAS_ULTRADES_MAXPLUS
    private static void RunExpBTabularQLearning(
        TextWriter output,
        FlexibleManufacturingSystem fms,
        SctMdpModel model,
        CoupledFmsReference coupled,
        UltraDES.MaxPlus.Shielding.SustainableRateCertificate certEps5,
        UltraDES.MaxPlus.Shielding.SustainableRateCertificate certSidakQ95,
        StreamWriter csv)
    {
        const int batch = 2;
        const int episodes = 100;
        const int nSeeds = 5;
        var dm = new TruncatedNormalDurationModel(0.35f, 0.2f, 3.0f);
        var table = fms.Transitions;
        var eventToId = new Dictionary<AbstractEvent, int>(model.Events.Length);
        for (int i = 0; i < model.Events.Length; i++) eventToId[model.Events[i]] = i;

        var configs = new (string Label, Func<IShield?> Factory)[]
        {
            ("Unshielded Q-Learning", () => null),
            ("Shielded Q-Learning (eps=5%)", () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, certEps5, batch)),
            ("Shielded Q-Learning (Sidak Q95)", () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, certSidakQ95, batch))
        };

        output.WriteLine("## Exp (b) — Shield Inside Tabular Q-Learning Training from Episode 0 (FMS b = 2, 100 episodes x 5 seeds, TruncatedNormal CV=0.35)");
        output.WriteLine("| Config | Ep 1-20 Mean | Ep 21-50 Mean | Ep 51-100 Mean | Train CVaR95 | Train CVaR99 | Interv. % | Viol. % | Blk/NoProg | Final Greedy MC30 (Mean +- SD, CVaR95) |");
        output.WriteLine("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");

        foreach (var (cfgLabel, shieldFactory) in configs)
        {
            bool isShielded = cfgLabel != "Unshielded Q-Learning";
            var allTrainMks = new List<double>(episodes * nSeeds);
            var ep1_20 = new List<double>();
            var ep21_50 = new List<double>();
            var ep51_100 = new List<double>();
            double sumInterv = 0, sumViol = 0;
            int totalBlocks = 0, totalNoProg = 0;
            var greedyEvalMks = new List<double>();

            for (int s = 0; s < nSeeds; s++)
            {
                var qTable = new Dictionary<(int StateId, int EventId), double>();
                var trainRng = new Random(500 + s);
                double alpha = 0.25, gammaQ = 0.99;

                for (int ep = 0; ep < episodes; ep++)
                {
                    double epsExplore = 0.40 * Math.Pow(0.975, ep);
                    var shield = shieldFactory();
                    var metrics = isShielded ? new ShieldRunMetrics() : null;
                    var durRng = new Random(2000 + s * 1000 + ep);

                    var state = fms.InitialState;
                    var scheduler = fms.InitialScheduler;
                    var remaining = fms.InitialRestrition(batch);
                    ShieldState? shieldState = shield is not null
                        ? new ShieldState(state, new double[8], new int[8], 0, 0.0, false)
                        : null;

                    int prevSId = -1, prevEvId = -1;
                    double prevTime = 0.0;
                    bool completed = false;

                    for (int step = 0; step < 5000; step++)
                    {
                        if (remaining.Counts.All(p => !p.Key.IsControllable || p.Value == 0)
                            && state.Equals(fms.TargetState) && state.IsMarked)
                        {
                            completed = true;
                            break;
                        }

                        var enabled = table[state];
                        var timed = scheduler.Enabled;
                        int sId = model.TryGetIndex(state, out int idx) ? idx : -1;

                        if (shieldState is not null)
                        {
                            bool hasUnctrl = scheduler.ActiveClocks.Any(kv => !kv.Key.IsControllable && float.IsFinite(kv.Value));
                            shieldState = shieldState with { CurrentTime = scheduler.ElapsedTime, HasActiveUncontrollableTasks = hasUnctrl };
                        }

                        var feasibleCtrls = enabled.Keys.Where(e => e.IsControllable && timed.Contains(e) && remaining.CanFire(e)).ToArray();
                        AbstractEvent? chosen = null;

                        if (feasibleCtrls.Length > 0)
                        {
                            // Epsilon-greedy ordering over feasible controllables
                            AbstractEvent[] ordered;
                            if (trainRng.NextDouble() < epsExplore)
                                ordered = feasibleCtrls.OrderBy(_ => trainRng.NextDouble()).ToArray();
                            else
                                ordered = feasibleCtrls.OrderByDescending(e => qTable.GetValueOrDefault((sId, eventToId[e]), 0.0)).ToArray();

                            if (shield is null || shieldState is null)
                            {
                                chosen = ordered[0];
                            }
                            else
                            {
                                metrics!.TotalDecisions++;
                                for (int k = 0; k < ordered.Length; k++)
                                {
                                    var dec = shield.Evaluate(shieldState, ordered[k]);
                                    if (dec.Allowed) { chosen = ordered[k]; break; }
                                    if (k == 0) metrics.Interventions++;
                                    if (dec.Verdict == ShieldVerdict.DeniedNoProgress) metrics.NoProgressRejections++;
                                }
                            }
                        }

                        chosen ??= enabled.Keys.Where(e => !e.IsControllable && timed.Contains(e))
                            .OrderBy(e => scheduler[e]).ThenBy(e => e.ToString(), StringComparer.Ordinal).FirstOrDefault();
                        if (chosen is null && feasibleCtrls.Length > 0) chosen = feasibleCtrls[0];
                        if (chosen is null) break;

                        double prevElapsed = scheduler.ElapsedTime;
                        scheduler = scheduler.Update(chosen, dm, durRng);
                        state = enabled[chosen];
                        if (chosen.IsControllable) remaining = remaining.Update(chosen);

                        if (shield is not null && shieldState is not null)
                        {
                            shieldState = shield.Advance(shieldState, chosen, null, null, state, scheduler.ElapsedTime, null);
                            if (!chosen.IsControllable && metrics is not null)
                            {
                                var mon = shield.Monitor(shieldState, chosen);
                                metrics.Checkpoints++;
                                if (!mon.Allowed) metrics.EnvelopeViolations++;
                            }
                        }

                        // Tabular Q-learning update on controllable transitions (reward = -dt)
                        if (chosen.IsControllable && sId >= 0)
                        {
                            if (prevSId >= 0 && prevEvId >= 0)
                            {
                                double r = -(prevElapsed - prevTime);
                                double maxNext = feasibleCtrls.Length > 0
                                    ? feasibleCtrls.Max(e => qTable.GetValueOrDefault((sId, eventToId[e]), 0.0))
                                    : 0.0;
                                double oldQ = qTable.GetValueOrDefault((prevSId, prevEvId), 0.0);
                                qTable[(prevSId, prevEvId)] = oldQ + alpha * (r + gammaQ * maxNext - oldQ);
                            }
                            prevSId = sId;
                            prevEvId = eventToId[chosen];
                            prevTime = prevElapsed;
                        }
                    }

                    if (prevSId >= 0 && prevEvId >= 0)
                    {
                        double rTerm = -(scheduler.ElapsedTime - prevTime) + (completed ? 0.0 : -1000.0);
                        double oldQ = qTable.GetValueOrDefault((prevSId, prevEvId), 0.0);
                        qTable[(prevSId, prevEvId)] = oldQ + alpha * (rTerm - oldQ);
                    }

                    double mk = scheduler.ElapsedTime;
                    allTrainMks.Add(mk);
                    if (ep < 20) ep1_20.Add(mk);
                    else if (ep < 50) ep21_50.Add(mk);
                    else ep51_100.Add(mk);
                    if (!completed) totalBlocks++;
                    if (metrics is not null)
                    {
                        sumInterv += metrics.InterventionRate;
                        sumViol += metrics.ViolationRate;
                        totalNoProg += metrics.NoProgressRejections;
                    }
                    csv.WriteLine(string.Create(CultureInfo.InvariantCulture,
                        $"{cfgLabel},{s},{ep + 1},{mk:F6},{completed},{metrics?.InterventionRate ?? 0:F6},{metrics?.ViolationRate ?? 0:F6},{metrics?.NoProgressRejections ?? 0}"));
                }

                // Greedy evaluation on 30 MC test seeds (100..129)
                Func<AbstractState, IReadOnlyList<(AbstractEvent Event, double Value)>> greedyRank =
                    st =>
                    {
                        if (!table.TryGetValue(st, out var row)) return [];
                        int sId = model.TryGetIndex(st, out int idx) ? idx : -1;
                        return row.Keys.Where(e => e.IsControllable)
                            .Select(e => (e, sId >= 0 ? qTable.GetValueOrDefault((sId, eventToId[e]), 0.0) : 0.0))
                            .OrderByDescending(p => p.Item2).ToArray();
                    };

                for (int i = 0; i < 30; i++)
                {
                    var evalShield = shieldFactory();
                    var (_, gMk) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(
                        fms, batch, greedyRank, dm, new Random(100 + i), shield: evalShield);
                    greedyEvalMks.Add(gMk);
                }
            }

            var arr = allTrainMks.ToArray();
            double cvar95 = ComputeCVaR(arr, 0.95);
            double cvar99 = ComputeCVaR(arr, 0.99);
            double gMean = greedyEvalMks.Average();
            double gSd = Math.Sqrt(greedyEvalMks.Sum(v => (v - gMean) * (v - gMean)) / (greedyEvalMks.Count - 1));
            double gCvar95 = ComputeCVaR(greedyEvalMks.ToArray(), 0.95);
            string iStr = isShielded ? string.Create(CultureInfo.InvariantCulture, $"{100.0 * sumInterv / (episodes * nSeeds):F2}%") : "-";
            string vStr = isShielded ? string.Create(CultureInfo.InvariantCulture, $"{100.0 * sumViol / (episodes * nSeeds):F2}%") : "-";

            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"| {cfgLabel} | {ep1_20.Average():F2} | {ep21_50.Average():F2} | {ep51_100.Average():F2} | {cvar95:F2} | {cvar99:F2} | {iStr} | {vStr} | {totalBlocks}/{totalNoProg} | {gMean:F2} +- {gSd:F2} (CVaR95={gCvar95:F2}) |"));
        }
        output.WriteLine();
    }
#endif

    private static double ComputeCVaR(double[] values, double alpha)
    {
        if (values.Length == 0) return 0.0;
        var sorted = (double[])values.Clone();
        Array.Sort(sorted);
        int tailCount = Math.Max(1, (int)Math.Ceiling((1.0 - alpha) * sorted.Length));
        double sum = 0;
        for (int i = sorted.Length - tailCount; i < sorted.Length; i++) sum += sorted[i];
        return sum / tailCount;
    }

    private static string? ReadString(string[] args, string flag)
    {
        for (int i = 0; i < args.Length - 1; i++)
            if (args[i] == flag && !string.IsNullOrWhiteSpace(args[i + 1]))
                return args[i + 1];
        return null;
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
