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
/// Empirical benchmark for the max-plus sustainable-rate shield on the LACSED FMS,
/// comparing unshielded vs shielded Static MVI, Static W-MVI (gc=0.9999), Static SMDP,
/// ASMDP Dur, and ASMDP Hyb on nominal (b=2,4,10,20) and stochastic MC30 (b=4,10) scenarios.
/// </summary>
internal static class MaxPlusShieldBenchmark
{
    private const double Gamma = 0.7;
    private const double TCrit29 = 2.04523; // t_{0.975, 29}

    public static int Run(string[] args, TextWriter output)
    {
        string? exportCsv = ReadString(args, "--export-csv");
        var fms = new FlexibleManufacturingSystem();

        output.WriteLine("=== Max-Plus Sustainable-Rate Shield Benchmark (LACSED FMS) ===");
        output.WriteLine();

        // 1. Formal UltraDES supervisor verification
        var ver = FmsMaxPlusModel.VerifySupervisors(fms);
        output.WriteLine("## 1. Formal UltraDES Supervisor Verification (FMS)");
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"- Monolithic Supervisor: {ver.MonolithicStates} states, {ver.MonolithicTransitions} transitions, {ver.MonolithicTrimStates} trim states, {ver.MonolithicMarkedStates} marked states -> Nonblocking = {ver.MonolithicIsNonblocking}"));
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"- Modular Local Supervisors ({ver.LocalSupervisorCount}): sizes = [{string.Join(", ", ver.LocalStatesCounts)}], all locally nonblocking = {ver.LocalIsNonblocking.All(x => x)}, DFA.IsConflicting = {ver.LocalsAreConflicting}"));
        output.WriteLine();

        // 2. Certificates summary
        var certNominal = FmsMaxPlusModel.BuildCertificate(new FmsCertificateOptions(
            DemandPeriodFactor: 1.10, DurationScale: 1.0, Probabilistic: false, ConfidenceLevel: 1.0));
        var certQ90 = FmsMaxPlusModel.BuildQuantileCertificate(0.90);
        var certQ95 = FmsMaxPlusModel.BuildQuantileCertificate(0.95);
        var certQ99 = FmsMaxPlusModel.BuildQuantileCertificate(0.99);
        // Tight nominal test envelope (kappa_test = -1.0, i.e., testing directly against (n+1)T_c + v without +W headroom)
        var certTightNom = FmsMaxPlusModel.BuildCertificate(new FmsCertificateOptions(
            DemandPeriodFactor: 1.10, DurationScale: 1.0, TestSlack: -1.0, ClaimSlack: 0.0,
            Probabilistic: false, ConfidenceLevel: 1.0));

        output.WriteLine("## 2. Synthesized Max-Plus Sustainable-Rate Certificates");
        output.WriteLine("| Certificate | Scale | Machine LB | Job LB | Ref lambda* | Demand T | Cert T_c | Rate 1/T_c (b/s) | |S| / Pool | Offset W |");
        output.WriteLine("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
        void PrintCert(string label, FmsSustainableRateCertificate c) =>
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"| {label} | {c.DurationScale:F4} | {c.MachineLowerBound:F1} | {c.JobLowerBound:F1} | {c.ReferenceCycleTime:F1} | {c.DemandPeriod:F1} | {c.CertifiedPeriod:F1} | {c.GuaranteedRate:F5} | {c.CertifiedModeCount}/{c.CandidatePoolEvaluated} | {c.EnvelopeOffset:F1} |"));
        PrintCert("Nominal (det., 100%)", certNominal);
        PrintCert("Nominal Tight (kappa_test=-1)", certTightNom);
        PrintCert("Quantile 90% (CV=0.35)", certQ90);
        PrintCert("Quantile 95% (CV=0.35, main)", certQ95);
        PrintCert("Quantile 99% (CV=0.35)", certQ99);
        output.WriteLine();

        // Precompute static policies once (exact same value functions, avoids redundant VI solves across 30 seeds)
        var model = SctMdpModel.FromSystem(new MonolithicLogicalSystem(fms));
        var nomDurs = SemiMdpValueIterationSolver.ExtractNominalDurations(fms, model.Events);
        var isUnctrl = model.Events.Select(e => !e.IsControllable).ToArray();
        var nomRates = SemiMdpValueIterationSolver.RatesFromDurations(nomDurs, isUnctrl);
        var staticMviSol = ModifiedValueIterationSolver.Solve(model, Gamma, tolerance: 1e-10);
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

        var policies = new (string Name, Func<int, IDurationModel?, Random?, IShield?, ShieldRunMetrics?, (TimedSequence Seq, double Mk)> Run)[]
        {
            ("Static W-MVI (gc=0.9999)", (b, dm, rng, sh, met) =>
                AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankMvi(staticWmvi9999Sol), dm, rng, shield: sh, shieldMetrics: met)),
            ("Static MVI", (b, dm, rng, sh, met) =>
                AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankMvi(staticMviSol), dm, rng, shield: sh, shieldMetrics: met)),
            ("Static SMDP", (b, dm, rng, sh, met) =>
                AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankSmdp(staticSmdpSol), dm, rng, shield: sh, shieldMetrics: met)),
            ("ASMDP Dur", (b, dm, rng, sh, met) =>
            {
                var r = SemiMdpTimedSequenceGeneration.RunMonolithic(fms, b,
                    new SemiMdpConfig(Gamma: Gamma, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
                    dm, rng, prebuiltModel: model, warmStartSolution: staticSmdpSol, shield: sh, shieldMetrics: met);
                return (r.Sequence, r.Makespan);
            }),
            ("ASMDP Hyb", (b, dm, rng, sh, met) =>
            {
                var r = SemiMdpTimedSequenceGeneration.RunMonolithic(fms, b,
                    new SemiMdpConfig(Gamma: Gamma, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.Hybrid)),
                    dm, rng, prebuiltModel: model, warmStartSolution: staticSmdpSol, shield: sh, shieldMetrics: met);
                return (r.Sequence, r.Makespan);
            })
        };

        // 3. Nominal FMS sanity check across b = 2, 4, 10, 20
        output.WriteLine("## 3. Nominal FMS (Deterministic Sanity Check, b = 2, 4, 10, 20)");
        output.WriteLine("| Batch | Policy | Unshielded Mk | Unshielded Rate (b/s) | Shielded Mk (Nom) | Shielded Rate (b/s) | Interv. % | Viol. % | Blocks |");
        output.WriteLine("|---:|---|---:|---:|---:|---:|---:|---:|---:|");

        int[] nominalBatches = [2, 4, 10, 20];
        foreach (int b in nominalBatches)
        {
            foreach (var (name, run) in policies)
            {
                var (uSeq, uMk) = run(b, null, null, null, null);
                var shield = new FmsMaxPlusShield(fms, certNominal);
                var metrics = new ShieldRunMetrics();
                var (sSeq, sMk) = run(b, null, null, shield, metrics);
                int blocks = (uSeq.Completed ? 0 : 1) + (sSeq.Completed ? 0 : 1);
                output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"| {b} | {name} | {uMk:F2} | {b / uMk:F5} | {sMk:F2} | {b / sMk:F5} | {100.0 * metrics.InterventionRate:F2}% | {100.0 * metrics.ViolationRate:F2}% | {blocks} |"));
            }
        }
        output.WriteLine();

        // 4. Stochastic MC30 (b = 4 and b = 10, exact seeds 100..129)
        StreamWriter? csv = null;
        if (!string.IsNullOrWhiteSpace(exportCsv))
        {
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(exportCsv))!);
            csv = new StreamWriter(exportCsv, append: false);
            csv.WriteLine("Batch,ShieldConfig,Policy,Seed,Makespan,Throughput,Completed,InterventionRate,ViolationRate,MaxExcessPeriods,DecisionMs");
        }

        try
        {
            RunMc30Section(output, fms, policies, batch: 4, nSeeds: 30,
                [
                    ("Unshielded", null),
                    ("Shield Q95 (main)", certQ95),
                    ("Shield Q90 (sens.)", certQ90),
                    ("Shield Q99 (sens.)", certQ99),
                    ("Shield Nominal (det.)", certNominal),
                    ("Shield Tight (kappa=-1)", certTightNom)
                ], csv);

            RunMc30Section(output, fms, policies, batch: 10, nSeeds: 30,
                [
                    ("Unshielded", null),
                    ("Shield Q95 (main)", certQ95),
                    ("Shield Tight (kappa=-1)", certTightNom)
                ], csv);
        }
        finally
        {
            csv?.Dispose();
        }

        return 0;
    }

    private static void RunMc30Section(
        TextWriter output,
        FlexibleManufacturingSystem fms,
        (string Name, Func<int, IDurationModel?, Random?, IShield?, ShieldRunMetrics?, (TimedSequence Seq, double Mk)> Run)[] policies,
        int batch,
        int nSeeds,
        (string Label, FmsSustainableRateCertificate? Cert)[] configs,
        StreamWriter? csv)
    {
        var dm = new TruncatedNormalDurationModel(0.35f, 0.2f, 3.0f);
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"## 4. Stochastic FMS MC{nSeeds} (b = {batch}, seeds 100..{100 + nSeeds - 1}, TruncatedNormal CV=0.35 on [0.2, 3.0])"));
        output.WriteLine("| Config | Policy | Makespan (Mean +- SD) | Throughput (b/s) | Interv. % | Viol. % | Blocks | Paired Diff vs Unshielded W-MVI gc=0.9999 (95% t-CI) | W/T/L | Sign p |");
        output.WriteLine("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|");

        var refBaseline = new double[nSeeds];
        bool refPopulated = false;

        foreach (var (cfgLabel, cert) in configs)
        {
            for (int pIdx = 0; pIdx < policies.Length; pIdx++)
            {
                var (pName, run) = policies[pIdx];
                var mks = new double[nSeeds];
                var intervs = new double[nSeeds];
                var viols = new double[nSeeds];
                var maxEx = new double[nSeeds];
                var decMs = new double[nSeeds];
                var completed = new bool[nSeeds];

                Parallel.For(0, nSeeds, i =>
                {
                    int seed = 100 + i;
                    FmsMaxPlusShield? shield = cert is not null ? new FmsMaxPlusShield(fms, cert) : null;
                    ShieldRunMetrics? metrics = cert is not null ? new ShieldRunMetrics() : null;
                    var (seq, mk) = run(batch, dm, new Random(seed), shield, metrics);
                    completed[i] = seq.Completed;
                    mks[i] = mk;
                    if (metrics is not null)
                    {
                        intervs[i] = metrics.InterventionRate;
                        viols[i] = metrics.ViolationRate;
                        maxEx[i] = metrics.MaxEnvelopeExcessInPeriods;
                        decMs[i] = metrics.TotalDecisionMilliseconds;
                    }
                });

                if (csv is not null)
                {
                    for (int i = 0; i < nSeeds; i++)
                    {
                        csv.WriteLine(string.Create(CultureInfo.InvariantCulture,
                            $"{batch},{cfgLabel},{pName},{100 + i},{mks[i]:F6},{batch / mks[i]:F8},{completed[i]},{intervs[i]:F6},{viols[i]:F6},{maxEx[i]:F6},{decMs[i]:F4}"));
                    }
                }

                if (cert is null && pName == "Static W-MVI (gc=0.9999)")
                {
                    Array.Copy(mks, refBaseline, nSeeds);
                    refPopulated = true;
                }

                int blocks = completed.Count(c => !c);
                double mean = mks.Average();
                double sd = Math.Sqrt(mks.Sum(v => (v - mean) * (v - mean)) / (nSeeds - 1));
                double meanThroughput = mks.Average(v => batch / v);
                string intervStr = cert is not null ? string.Create(CultureInfo.InvariantCulture, $"{100.0 * intervs.Average():F2}%") : "-";
                string violStr = cert is not null ? string.Create(CultureInfo.InvariantCulture, $"{100.0 * viols.Average():F2}%") : "-";

                string diffStr = "baseline";
                string wtlStr = "-";
                string pStr = "-";
                if (refPopulated && !(cert is null && pName == "Static W-MVI (gc=0.9999)"))
                {
                    int wins = 0, ties = 0, losses = 0;
                    var diffs = new double[nSeeds];
                    for (int i = 0; i < nSeeds; i++)
                    {
                        diffs[i] = mks[i] - refBaseline[i];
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
                    $"| {cfgLabel} | {pName} | {mean:F2} +- {sd:F2} | {meanThroughput:F5} | {intervStr} | {violStr} | {blocks} | {diffStr} | {wtlStr} | {pStr} |"));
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
