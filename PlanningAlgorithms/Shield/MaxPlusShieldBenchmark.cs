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
/// Empirical benchmark for the formal <c>UltraDES.MaxPlus.Shielding</c> adapter and provisional
/// max-plus shield on the LACSED FMS across weak policies (FIFO, Uniform Random, Early-RL MVI-3iter),
/// good policies (W-MVI gc=0.9999, MVI, Static SMDP, ASMDP Dur/Hyb), nominal eps-sweep (0..20%),
/// formal Sidak Q90/Q95/Q99 certificates, MC30 (b=4, b=10), and FMS Regime-Shift (b=10).
/// </summary>
internal static class MaxPlusShieldBenchmark
{
    private const double Gamma = 0.7;
    private const double TCrit29 = 2.04523; // t_{0.975, 29}

    public static int Run(string[] args, TextWriter output)
    {
        string? exportCsv = ReadString(args, "--export-csv");
        var fms = new FlexibleManufacturingSystem();

        output.WriteLine("=== Max-Plus Sustainable-Rate Shield Benchmark (Formal UltraDES.MaxPlus + Provisional, LACSED FMS) ===");
        output.WriteLine();

        // 1. Formal UltraDES supervisor verification
        var ver = FmsMaxPlusModel.VerifySupervisors(fms);
        output.WriteLine("## 1. Formal UltraDES Supervisor Verification (FMS)");
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"- Monolithic Supervisor: {ver.MonolithicStates} states, {ver.MonolithicTransitions} transitions, {ver.MonolithicTrimStates} trim states, {ver.MonolithicMarkedStates} marked states -> Nonblocking = {ver.MonolithicIsNonblocking}"));
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"- Modular Local Supervisors ({ver.LocalSupervisorCount}): sizes = [{string.Join(", ", ver.LocalStatesCounts)}], all locally nonblocking = {ver.LocalIsNonblocking.All(x => x)}, DFA.IsConflicting = {ver.LocalsAreConflicting}"));
        output.WriteLine();

        // 2. Certificates summary & T_c divergence comparison
        var provNominal = FmsMaxPlusModel.BuildCertificate(new FmsCertificateOptions(
            DemandPeriodFactor: 1.10, DurationScale: 1.0, Probabilistic: false, ConfidenceLevel: 1.0));
        var provQ95 = FmsMaxPlusModel.BuildQuantileCertificate(0.95);

        output.WriteLine("## 2. Synthesized Certificates & T_c Comparison (Formal Heap-of-Pieces vs. Provisional Round Matrix)");
        output.WriteLine("| Implementation | Certificate | Scale | Cert T_c (s/batch) | Rate 1/T_c (b/s) | Probabilistic | Confidence |");
        output.WriteLine("|---|---|---:|---:|---:|---|---:|");
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"| Provisional (round matrix) | Nominal (det.) | {provNominal.DurationScale:F4} | {provNominal.CertifiedPeriod:F2} | {provNominal.GuaranteedRate:F5} | {provNominal.Probabilistic} | {provNominal.ConfidenceLevel:F2} |"));
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"| Provisional (round matrix) | Per-op Q95 (CV=0.35) | {provQ95.DurationScale:F4} | {provQ95.CertifiedPeriod:F2} | {provQ95.GuaranteedRate:F5} | {provQ95.Probabilistic} | {provQ95.ConfidenceLevel:F2} |"));

#if HAS_ULTRADES_MAXPLUS
        var (heapModel, nominalBatch, batchStarts) = FmsFormalShieldFactory.BuildFmsHeap(fms);
        double[] epsilons = [0.0, 0.025, 0.05, 0.10, 0.20];
        var formalNomCerts = epsilons.Select(eps => (
            Eps: eps,
            Label: string.Create(CultureInfo.InvariantCulture, $"Formal eps={100.0 * eps:0.#}%"),
            Cert: FmsFormalShieldFactory.BuildNominalCertificate(heapModel, nominalBatch, eps)
        )).ToArray();

        var formalSidakB4 = new[] { 0.90, 0.95, 0.99 }.Select(c => (
            Conf: c,
            Label: string.Create(CultureInfo.InvariantCulture, $"Formal Q{100.0 * c:0} (Sidak b=4)"),
            Cert: FmsFormalShieldFactory.BuildSidakCertificate(heapModel, nominalBatch, 4, c)
        )).ToArray();

        var formalSidakB10 = new[] { 0.90, 0.95, 0.99 }.Select(c => (
            Conf: c,
            Label: string.Create(CultureInfo.InvariantCulture, $"Formal Q{100.0 * c:0} (Sidak b=10)"),
            Cert: FmsFormalShieldFactory.BuildSidakCertificate(heapModel, nominalBatch, 10, c)
        )).ToArray();

        foreach (var item in formalNomCerts)
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"| Formal UltraDES.MaxPlus | {item.Label} | {item.Cert.CertifiedDurationFactor:F4} | {item.Cert.CertifiedPeriod:F2} | {item.Cert.GuaranteedRate:F5} | {item.Cert.HorizonOperations.HasValue} | {item.Cert.ConfidenceLevel:F2} |"));
        foreach (var item in formalSidakB4)
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"| Formal UltraDES.MaxPlus | {item.Label} | {item.Cert.CertifiedDurationFactor:F4} | {item.Cert.CertifiedPeriod:F2} | {item.Cert.GuaranteedRate:F5} | {item.Cert.HorizonOperations.HasValue} | {item.Cert.ConfidenceLevel:F2} |"));
        foreach (var item in formalSidakB10)
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"| Formal UltraDES.MaxPlus | {item.Label} | {item.Cert.CertifiedDurationFactor:F4} | {item.Cert.CertifiedPeriod:F2} | {item.Cert.GuaranteedRate:F5} | {item.Cert.HorizonOperations.HasValue} | {item.Cert.ConfidenceLevel:F2} |"));
#endif
        output.WriteLine();

        // Precompute static & early-RL policies once
        var model = SctMdpModel.FromSystem(new MonolithicLogicalSystem(fms));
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

        // Weak policy 1: FIFO / first-enabled controllable event (ascending numeric label)
        var table = fms.Transitions;
        Func<AbstractState, IReadOnlyList<(AbstractEvent Event, double Value)>> RankFifo() =>
            s =>
            {
                if (!table.TryGetValue(s, out var row)) return [];
                return row.Keys
                    .Where(e => e.IsControllable)
                    .OrderBy(e => int.TryParse(e.ToString(), out int n) ? n : int.MaxValue)
                    .Select((e, idx) => (e, (double)(1000 - idx)))
                    .ToArray();
            };

        // Weak policy 2: Uniform random over enabled controllable events (independent policy seed per episode)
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

        var policies = new (string Name, bool IsWeak, bool IsSlowAdaptive, Func<int, int, IDurationModel?, Random?, Func<AbstractEvent, int, float>?, IShield?, ShieldRunMetrics?, (TimedSequence Seq, double Mk)> Run)[]
        {
            ("FIFO (Weak)", true, false, (b, _, dm, rng, ov, sh, met) =>
                AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankFifo(), dm, rng, ov, shield: sh, shieldMetrics: met)),
            ("Random Uniform (Weak)", true, false, (b, polSeed, dm, rng, ov, sh, met) =>
                AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankRandom(new Random(polSeed)), dm, rng, ov, shield: sh, shieldMetrics: met)),
            ("Early-RL MVI-3iter (Weak)", true, false, (b, _, dm, rng, ov, sh, met) =>
                AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankMvi(earlyRlMviSol), dm, rng, ov, shield: sh, shieldMetrics: met)),
            ("Static W-MVI (gc=0.9999)", false, false, (b, _, dm, rng, ov, sh, met) =>
                AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankMvi(staticWmvi9999Sol), dm, rng, ov, shield: sh, shieldMetrics: met)),
            ("Static MVI", false, false, (b, _, dm, rng, ov, sh, met) =>
                AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankMvi(staticMviSol), dm, rng, ov, shield: sh, shieldMetrics: met)),
            ("Static SMDP", false, false, (b, _, dm, rng, ov, sh, met) =>
                AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankSmdp(staticSmdpSol), dm, rng, ov, shield: sh, shieldMetrics: met)),
            ("ASMDP Dur", false, true, (b, _, dm, rng, ov, sh, met) =>
            {
                var r = SemiMdpTimedSequenceGeneration.RunMonolithic(fms, b,
                    new SemiMdpConfig(Gamma: Gamma, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
                    dm, rng, ov, prebuiltModel: model, warmStartSolution: staticSmdpSol, shield: sh, shieldMetrics: met);
                return (r.Sequence, r.Makespan);
            }),
            ("ASMDP Hyb", false, true, (b, _, dm, rng, ov, sh, met) =>
            {
                var r = SemiMdpTimedSequenceGeneration.RunMonolithic(fms, b,
                    new SemiMdpConfig(Gamma: Gamma, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.Hybrid)),
                    dm, rng, ov, prebuiltModel: model, warmStartSolution: staticSmdpSol, shield: sh, shieldMetrics: met);
                return (r.Sequence, r.Makespan);
            })
        };

        StreamWriter? csv = null;
        if (!string.IsNullOrWhiteSpace(exportCsv))
        {
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(exportCsv))!);
            csv = new StreamWriter(exportCsv, append: false);
            csv.WriteLine("Scenario,Batch,ShieldConfig,Policy,Seed,Makespan,Throughput,Completed,InterventionRate,ViolationRate,NoProgressCount,DecisionMs");
        }

        try
        {
#if HAS_ULTRADES_MAXPLUS
            var b4Configs = new List<(string Label, bool RunOnSlowAdaptive, Func<IShield?> Factory)>
            {
                ("Unshielded", true, () => null)
            };
            foreach (var item in formalNomCerts)
                b4Configs.Add((item.Label, item.Eps is 0.0 or 0.05 or 0.10 or 0.20,
                    () => FmsFormalShieldFactory.CreateAdapter(fms, heapModel, nominalBatch, batchStarts, item.Cert, 4)));
            foreach (var item in formalSidakB4)
                b4Configs.Add((item.Label, item.Conf == 0.95,
                    () => FmsFormalShieldFactory.CreateAdapter(fms, heapModel, nominalBatch, batchStarts, item.Cert, 4)));
            b4Configs.Add(("Provisional Nominal (Tc=216)", false, () => new FmsMaxPlusShield(fms, provNominal)));

            RunMc30Section(output, policies, batch: 4, nSeeds: 30, b4Configs, csv);

            var b10Configs = new List<(string Label, bool RunOnSlowAdaptive, Func<IShield?> Factory)>
            {
                ("Unshielded", true, () => null)
            };
            foreach (var item in formalNomCerts)
                b10Configs.Add((item.Label, item.Eps is 0.0 or 0.05 or 0.10 or 0.20,
                    () => FmsFormalShieldFactory.CreateAdapter(fms, heapModel, nominalBatch, batchStarts, item.Cert, 10)));
            foreach (var item in formalSidakB10)
                b10Configs.Add((item.Label, item.Conf == 0.95,
                    () => FmsFormalShieldFactory.CreateAdapter(fms, heapModel, nominalBatch, batchStarts, item.Cert, 10)));

            RunMc30Section(output, policies, batch: 10, nSeeds: 30, b10Configs, csv);

            // 5. Regime-Shift scenario (FMS b=10: Lathe '42' & Mill '52','54' degrade to 95 at obs>=40)
            var regimeConfigs = new (string Label, Func<IShield?> Factory)[]
            {
                ("Unshielded", () => null),
                ("Formal eps=0%", () => FmsFormalShieldFactory.CreateAdapter(fms, heapModel, nominalBatch, batchStarts, formalNomCerts[0].Cert, 10)),
                ("Formal eps=5%", () => FmsFormalShieldFactory.CreateAdapter(fms, heapModel, nominalBatch, batchStarts, formalNomCerts[2].Cert, 10)),
                ("Formal eps=10%", () => FmsFormalShieldFactory.CreateAdapter(fms, heapModel, nominalBatch, batchStarts, formalNomCerts[3].Cert, 10)),
                ("Formal eps=20%", () => FmsFormalShieldFactory.CreateAdapter(fms, heapModel, nominalBatch, batchStarts, formalNomCerts[4].Cert, 10)),
                ("Formal Q95 (Sidak b=10)", () => FmsFormalShieldFactory.CreateAdapter(fms, heapModel, nominalBatch, batchStarts, formalSidakB10[1].Cert, 10))
            };
            RunRegimeShiftSection(output, policies, regimeConfigs, csv);
#else
            var fallbackConfigs = new List<(string Label, bool RunOnSlowAdaptive, Func<IShield?> Factory)>
            {
                ("Unshielded", true, () => null),
                ("Provisional Nominal (Tc=216)", true, () => new FmsMaxPlusShield(fms, provNominal)),
                ("Provisional Q95", true, () => new FmsMaxPlusShield(fms, provQ95))
            };
            RunMc30Section(output, policies, batch: 4, nSeeds: 30, fallbackConfigs, csv);
#endif
        }
        finally
        {
            csv?.Dispose();
        }

        return 0;
    }

    private static void RunMc30Section(
        TextWriter output,
        (string Name, bool IsWeak, bool IsSlowAdaptive, Func<int, int, IDurationModel?, Random?, Func<AbstractEvent, int, float>?, IShield?, ShieldRunMetrics?, (TimedSequence Seq, double Mk)> Run)[] policies,
        int batch,
        int nSeeds,
        IReadOnlyList<(string Label, bool RunOnSlowAdaptive, Func<IShield?> Factory)> configs,
        StreamWriter? csv)
    {
        var dm = new TruncatedNormalDurationModel(0.35f, 0.2f, 3.0f);
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"## 3. Stochastic FMS MC{nSeeds} (b = {batch}, seeds 100..{100 + nSeeds - 1}, TruncatedNormal CV=0.35 on [0.2, 3.0])"));
        output.WriteLine("| Policy | Shield Config | Makespan (Mean +- SD) | Throughput (b/s) | Interv. % | Viol. % | Blk/NoProg | Paired Diff vs Same Policy Unshielded (95% t-CI) | W/T/L | Sign p |");
        output.WriteLine("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|");

        foreach (var (pName, _, isSlow, run) in policies)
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
                });

                if (csv is not null)
                {
                    for (int i = 0; i < nSeeds; i++)
                    {
                        csv.WriteLine(string.Create(CultureInfo.InvariantCulture,
                            $"MC30,{batch},{cfgLabel},{pName},{100 + i},{mks[i]:F6},{batch / mks[i]:F8},{completed[i]},{intervs[i]:F6},{viols[i]:F6},{noProgs[i]},{decMs[i]:F4}"));
                    }
                }

                if (!isShielded) unshieldedMks = mks;

                int blocks = completed.Count(c => !c);
                int totalNoProg = noProgs.Sum();
                double mean = mks.Average();
                double sd = Math.Sqrt(mks.Sum(v => (v - mean) * (v - mean)) / (nSeeds - 1));
                double meanThroughput = mks.Average(v => batch / v);
                string intervStr = isShielded ? string.Create(CultureInfo.InvariantCulture, $"{100.0 * intervs.Average():F2}%") : "-";
                string violStr = isShielded ? string.Create(CultureInfo.InvariantCulture, $"{100.0 * viols.Average():F2}%") : "-";

                string diffStr = "baseline";
                string wtlStr = "-";
                string pStr = "-";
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
                    $"| {pName} | {cfgLabel} | {mean:F2} +- {sd:F2} | {meanThroughput:F5} | {intervStr} | {violStr} | {blocks}/{totalNoProg} | {diffStr} | {wtlStr} | {pStr} |"));
            }
        }
        output.WriteLine();
    }

    private static void RunRegimeShiftSection(
        TextWriter output,
        (string Name, bool IsWeak, bool IsSlowAdaptive, Func<int, int, IDurationModel?, Random?, Func<AbstractEvent, int, float>?, IShield?, ShieldRunMetrics?, (TimedSequence Seq, double Mk)> Run)[] policies,
        (string Label, Func<IShield?> Factory)[] configs,
        StreamWriter? csv)
    {
        // Exact FMS Regime-Shift from SemiMdpBenchmark: Lathe ('42') & Mill ('52','54') degrade to 95 at obs >= 40
        static float OverrideFn(AbstractEvent ev, int obs) =>
            (obs >= 40 && (ev.ToString() == "42" || ev.ToString() == "52" || ev.ToString() == "54")) ? 95f : -1f;

        output.WriteLine("## 4. FMS Regime-Shift (b = 10, Lathe '42' & Mill '52','54' degrade to 95 s at obs >= 40)");
        output.WriteLine("| Policy | Shield Config | Makespan | Throughput (b/s) | Interv. % | Viol. % | Blk/NoProg | Delta vs Unshielded |");
        output.WriteLine("|---|---|---:|---:|---:|---:|---:|---:|");

        foreach (var (pName, _, _, run) in policies)
        {
            if (pName.StartsWith("Random", StringComparison.Ordinal)) continue;
            double unshieldedMk = 0;
            foreach (var (cfgLabel, shieldFactory) in configs)
            {
                bool isShielded = cfgLabel != "Unshielded";
                IShield? shield = shieldFactory();
                ShieldRunMetrics? metrics = isShielded ? new ShieldRunMetrics() : null;
                var (seq, mk) = run(10, 1000, null, new Random(42), OverrideFn, shield, metrics);
                if (!isShielded) unshieldedMk = mk;
                int blocks = seq.Completed ? 0 : 1;
                int noProg = metrics?.NoProgressRejections ?? 0;
                string intervStr = isShielded ? string.Create(CultureInfo.InvariantCulture, $"{100.0 * (metrics?.InterventionRate ?? 0):F2}%") : "-";
                string violStr = isShielded ? string.Create(CultureInfo.InvariantCulture, $"{100.0 * (metrics?.ViolationRate ?? 0):F2}%") : "-";
                string deltaStr = isShielded ? string.Create(CultureInfo.InvariantCulture, $"{mk - unshieldedMk:+0.00;-0.00;0.00}") : "baseline";
                output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"| {pName} | {cfgLabel} | {mk:F2} | {10.0 / mk:F5} | {intervStr} | {violStr} | {blocks}/{noProg} | {deltaStr} |"));
                csv?.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"RegimeShift,10,{cfgLabel},{pName},42,{mk:F6},{10.0 / mk:F8},{seq.Completed},{metrics?.InterventionRate ?? 0:F6},{metrics?.ViolationRate ?? 0:F6},{noProg},{metrics?.TotalDecisionMilliseconds ?? 0:F4}"));
            }
        }
        output.WriteLine();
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
