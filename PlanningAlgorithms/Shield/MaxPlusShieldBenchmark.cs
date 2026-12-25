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
/// Audited empirical evaluation suite for the coupled 16-slot <c>UltraDES.MaxPlus.Shielding</c> adapter:
/// - Nominal sanity check (b = 2, 4, 10 -> 429, 743, 1685 with 0% interventions across eps in {0%, 5%, 10%})
/// - Exp (a): MC30 (b = 4, b = 10) with passive Unshielded monitoring, exact Rockafellar-Uryasev ES95,
///   Holm-Bonferroni adjusted p-values, Wilcoxon signed-rank p, ForcedBypass accounting, and n=60 fresh holdout validation
/// - Exp (c): Strong regime shifts (Robot/Mill 1.5x-2.5x) & one-shot breakdowns (+80/+115/+150 s),
///   explicit Single vs T4 Claim-envelope separation, deterministic + stochastic MC30, RFC-4180 CSV
/// - Exp (b): Shield inside tabular Q-learning from Episode 0 (b = 2, n = 30 independent training seeds x 100 episodes),
///   masked Bellman target, full 2x2 training/deployment factorial evaluation, and training-seed-level paired inference
/// </summary>
public static class MaxPlusShieldBenchmark
{
    private const double Gamma = 0.7;
    private const double TCrit29 = 2.04523; // t_{0.975, 29}
    private const double TCrit59 = 2.000995; // t_{0.975, 59}

    /// <summary>Empty-mask contract used by every shielded run in this process.</summary>
    internal static ShieldEmptyMaskPolicy ActiveEmptyMaskPolicy = ShieldEmptyMaskPolicy.StrictAbort;

    /// <summary>Whether newly created coupled adapters enable T3b certified continuation.</summary>
    internal static bool ActiveCertifiedContinuation;

    /// <summary>Runs the selected benchmark experiments and writes Markdown + CSV outputs.</summary>
    public static int Run(string[] args, TextWriter output)
    {
        string outDir = ReadString(args, "--out-dir") ?? "/workspace/maxplus_shield";
        Directory.CreateDirectory(outDir);
        bool runHoldoutOnly = args.Contains("--holdout-only");
        bool runV4 = args.Contains("--v4");
        if (runV4)
        {
            ActiveEmptyMaskPolicy = ShieldEmptyMaskPolicy.CertifiedContinuation;
            ActiveCertifiedContinuation = true;
            FmsFormalShieldFactory.EnableCertifiedContinuationByDefault = true;
            runHoldoutOnly = false;
        }
        bool runA = !runV4 && (args.Contains("--exp-a") || (!runHoldoutOnly && !args.Contains("--exp-b") && !args.Contains("--exp-c")));
        bool runC = !runV4 && (args.Contains("--exp-c") || (!runHoldoutOnly && !args.Contains("--exp-a") && !args.Contains("--exp-b")));
        bool runB = !runV4 && (args.Contains("--exp-b") || (!runHoldoutOnly && !args.Contains("--exp-a") && !args.Contains("--exp-c")));
        bool runV4Holdout = runV4 && !args.Contains("--v4-skip-holdout");
        if (runV4 && args.Contains("--v4-exp-c")) runC = true;
        if (runV4 && args.Contains("--v4-exp-b")) runB = true;

        var fms = new FlexibleManufacturingSystem();
        var model = SctMdpModel.FromSystem(new MonolithicLogicalSystem(fms));

        output.WriteLine("=== Coupled 16-Slot Max-Plus Sustainable-Rate Shield Benchmark (Audited Revision) ===");
        output.WriteLine();

        var ver = FmsMaxPlusModel.VerifySupervisors(fms);
        output.WriteLine("## 1. Formal UltraDES Supervisor Verification (FMS)");
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"- Monolithic Supervisor: {ver.MonolithicStates} states, {ver.MonolithicTransitions} transitions, {ver.MonolithicTrimStates} trim states, {ver.MonolithicMarkedStates} marked -> Nonblocking = {ver.MonolithicIsNonblocking}"));
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"- Modular Local Supervisors ({ver.LocalSupervisorCount}): sizes = [{string.Join(", ", ver.LocalStatesCounts)}], all nonblocking = {ver.LocalIsNonblocking.All(x => x)}, DFA.IsConflicting = {ver.LocalsAreConflicting}"));
        output.WriteLine("- Note: Supervisor nonblocking establishes open-loop logical liveness; closed-loop completion and ForcedBypasses are logged explicitly per run.");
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
        var redHorB4 = FmsFormalShieldFactory.BuildCoupledSidakCertificate(coupled, 4, 0.95, horizonOpsOverride: 4 * 14);

        var sidakB10 = new[] { 0.90, 0.95, 0.99 }.Select(c => (
            Conf: c,
            Label: string.Create(CultureInfo.InvariantCulture, $"Sidak Q{100.0 * c:0} (b=10)"),
            Cert: FmsFormalShieldFactory.BuildCoupledSidakCertificate(coupled, 10, c)
        )).ToArray();
        var redHorB10 = FmsFormalShieldFactory.BuildCoupledSidakCertificate(coupled, 10, 0.95, horizonOpsOverride: 10 * 14);

        output.WriteLine("## 2. Coupled 16-Slot Certificates (Karp T* = 157.0 s/batch, 44-Event Aligned WithTransientOffset + AllowExcessNonIncreasingRecovery)");
        output.WriteLine("| Certificate | Scale | Cert T_c (s/batch) | Offset W (s) | Rate 1/T_c (b/s) | Horizon Ops |");
        output.WriteLine("|---|---:|---:|---:|---:|---:|");
        void PrintCert(string name, UltraDES.MaxPlus.Shielding.SustainableRateCertificate c) =>
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"| {name} | {c.CertifiedDurationFactor:F4} | {c.CertifiedPeriod:F2} | {c.EnvelopeOffset:F2} | {c.GuaranteedRate:F5} | {(c.HorizonOperations.HasValue ? c.HorizonOperations.Value.ToString(CultureInfo.InvariantCulture) : "inf")} |"));
        foreach (var item in nomCerts) PrintCert(item.Label, item.Cert);
        foreach (var item in sidakB4) PrintCert(item.Label, item.Cert);
        PrintCert("T5c Sensitivity Sidak Q95 (b=4; 14b near-crit triage)", redHorB4);
        foreach (var item in sidakB10) PrintCert(item.Label, item.Cert);
        PrintCert("T5c Sensitivity Sidak Q95 (b=10; 14b near-crit triage)", redHorB10);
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

        // 3. Nominal sanity check (report per-config interventions & violations for eps=0%, 5%, 10%)
        output.WriteLine("## 3. Nominal Sanity Check (Static SMDP, Coupled 16-Slot Model, b = 2, 4, 10)");
        output.WriteLine("| Batch | Unshielded Mk | eps=0% Mk (Int%/Viol%) | eps=5% Mk (Int%/Viol%) | eps=10% Mk (Int%/Viol%) |");
        output.WriteLine("|---:|---:|---:|---:|---:|");
        foreach (int b in new[] { 2, 4, 10 })
        {
            var (uSeq, uMk) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankSmdp(staticSmdpSol));
            var m0 = new ShieldRunMetrics();
            var (seq0, s0) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankSmdp(staticSmdpSol),
                shield: FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, nomCerts[0].Cert, b), shieldMetrics: m0,
                emptyMaskPolicy: ActiveEmptyMaskPolicy);
            var m5 = new ShieldRunMetrics();
            var (seq5, s5) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankSmdp(staticSmdpSol),
                shield: FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, nomCerts[2].Cert, b), shieldMetrics: m5,
                emptyMaskPolicy: ActiveEmptyMaskPolicy);
            var m10 = new ShieldRunMetrics();
            var (seq10, s10) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankSmdp(staticSmdpSol),
                shield: FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, nomCerts[3].Cert, b), shieldMetrics: m10,
                emptyMaskPolicy: ActiveEmptyMaskPolicy);
            static string NomCell(TimedSequence seq, double mk, ShieldRunMetrics m) =>
                seq.Completed
                    ? string.Create(CultureInfo.InvariantCulture, $"{mk:F2} ({100.0 * m.InterventionRate:F2}%/{100.0 * m.ViolationRate:F2}%; events={seq.Sequence.Length})")
                    : string.Create(CultureInfo.InvariantCulture, $"INCOMPLETE (partial {mk:F2}; events={seq.Sequence.Length}; aborts={m.StrictShieldAborts})");
            output.WriteLine($"| {b} | {(uSeq.Completed ? uMk.ToString("F2", CultureInfo.InvariantCulture) : "INCOMPLETE")} | {NomCell(seq0, s0, m0)} | {NomCell(seq5, s5, m5)} | {NomCell(seq10, s10, m10)} |");
        }
        output.WriteLine();

        var policies = new (string Name, bool IsSlowAdaptive, Func<int, int, IDurationModel?, Random?, Func<AbstractEvent, int, float>?, IShield?, ShieldRunMetrics?, bool, (TimedSequence Seq, double Mk)> Run)[]
        {
            ("Static W-MVI (gc=0.9999)", false, (b, _, dm, rng, ov, sh, met, passive) =>
                AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankMvi(staticWmvi9999Sol), dm, rng, ov, shield: sh, shieldMetrics: met, passiveMonitorOnly: passive, emptyMaskPolicy: ActiveEmptyMaskPolicy)),
            ("Static MVI", false, (b, _, dm, rng, ov, sh, met, passive) =>
                AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankMvi(staticMviSol), dm, rng, ov, shield: sh, shieldMetrics: met, passiveMonitorOnly: passive, emptyMaskPolicy: ActiveEmptyMaskPolicy)),
            ("Static SMDP", false, (b, _, dm, rng, ov, sh, met, passive) =>
                AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankSmdp(staticSmdpSol), dm, rng, ov, shield: sh, shieldMetrics: met, passiveMonitorOnly: passive, emptyMaskPolicy: ActiveEmptyMaskPolicy)),
            ("ASMDP Dur", true, (b, _, dm, rng, ov, sh, met, passive) =>
            {
                var r = SemiMdpTimedSequenceGeneration.RunMonolithic(fms, b,
                    new SemiMdpConfig(Gamma: Gamma, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
                    dm, rng, ov, prebuiltModel: model, warmStartSolution: staticSmdpSol, shield: sh, shieldMetrics: met, passiveMonitorOnly: passive, emptyMaskPolicy: ActiveEmptyMaskPolicy);
                return (r.Sequence, r.Makespan);
            }),
            ("ASMDP Hyb", true, (b, _, dm, rng, ov, sh, met, passive) =>
            {
                var r = SemiMdpTimedSequenceGeneration.RunMonolithic(fms, b,
                    new SemiMdpConfig(Gamma: Gamma, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.Hybrid)),
                    dm, rng, ov, prebuiltModel: model, warmStartSolution: staticSmdpSol, shield: sh, shieldMetrics: met, passiveMonitorOnly: passive, emptyMaskPolicy: ActiveEmptyMaskPolicy);
                return (r.Sequence, r.Makespan);
            }),
            ("FIFO (Weak)", false, (b, _, dm, rng, ov, sh, met, passive) =>
                AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankFifo(), dm, rng, ov, shield: sh, shieldMetrics: met, passiveMonitorOnly: passive, emptyMaskPolicy: ActiveEmptyMaskPolicy)),
            ("Random Uniform (Weak)", false, (b, polSeed, dm, rng, ov, sh, met, passive) =>
                AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankRandom(new Random(polSeed)), dm, rng, ov, shield: sh, shieldMetrics: met, passiveMonitorOnly: passive, emptyMaskPolicy: ActiveEmptyMaskPolicy)),
            ("Early-RL MVI-3iter (Weak)", false, (b, _, dm, rng, ov, sh, met, passive) =>
                AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankMvi(earlyRlMviSol), dm, rng, ov, shield: sh, shieldMetrics: met, passiveMonitorOnly: passive, emptyMaskPolicy: ActiveEmptyMaskPolicy)),
            ("Adversarial Worst-Q", false, (b, _, dm, rng, ov, sh, met, passive) =>
                AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, b, RankAdversarialWorstQ(), dm, rng, ov, shield: sh, shieldMetrics: met, passiveMonitorOnly: passive, emptyMaskPolicy: ActiveEmptyMaskPolicy))
        };

        // Experiment (a): MC30 b=4 & b=10 + Holm-Bonferroni correction + n=60 fresh holdout validation
        if (runA)
        {
            using var csvA = new StreamWriter(Path.Combine(outDir, "exp_a_mc30.csv"), append: false);
            csvA.WriteLine("Batch,ShieldConfig,Policy,Seed,Makespan,Throughput,Completed,InterventionRate,ViolationRate,NoProgressCount,WaitFallbacks,ForcedBypasses,Recoveries,DecisionMs,StrictShieldAborts,CertifiedContinuations,OutsideEnvelopeDecisions,ExecutedControllableDecisions");

            var b4Configs = new List<(string Label, bool RunOnSlow, bool Passive, Func<IShield?> Factory)>
            {
                ("Unshielded (mon: eps=5%)", true, true, () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, nomCerts[2].Cert, 4))
            };
            foreach (var item in nomCerts)
                b4Configs.Add((item.Label, item.Eps is 0.0 or 0.05 or 0.10, false,
                    () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, item.Cert, 4)));
            foreach (var item in sidakB4)
                b4Configs.Add((item.Label, item.Conf == 0.95, false,
                    () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, item.Cert, 4)));
            b4Configs.Add(("T5c Sensitivity Q95 (b=4; 14b)", false, false,
                () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, redHorB4, 4)));

            var b10Configs = new List<(string Label, bool RunOnSlow, bool Passive, Func<IShield?> Factory)>
            {
                ("Unshielded (mon: eps=5%)", true, true, () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, nomCerts[2].Cert, 10))
            };
            foreach (var item in nomCerts)
                b10Configs.Add((item.Label, item.Eps is 0.0 or 0.05 or 0.10, false,
                    () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, item.Cert, 10)));
            foreach (var item in sidakB10)
                b10Configs.Add((item.Label, item.Conf == 0.95, false,
                    () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, item.Cert, 10)));
            b10Configs.Add(("T5c Sensitivity Q95 (b=10; 14b)", false, false,
                () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, redHorB10, 10)));

            var allRowsA = new List<McRowResult>();
            allRowsA.AddRange(CollectMcRows(policies, batch: 4, startSeed: 100, nSeeds: 30, b4Configs, csvA));
            allRowsA.AddRange(CollectMcRows(policies, batch: 10, startSeed: 100, nSeeds: 30, b10Configs, csvA));
            ApplyHolmBonferroni(allRowsA);

            PrintMcTable(output, "Exp (a) — MC30 (b = 4)", allRowsA.Where(r => r.Batch == 4).ToList(), 30, 100);
            PrintMcTable(output, "Exp (a) — MC30 (b = 10)", allRowsA.Where(r => r.Batch == 10).ToList(), 30, 100);

            // Prespecified independent holdout validation (n = 60, fresh seeds 200..259)
            using var csvHoldout = new StreamWriter(Path.Combine(outDir, "exp_a_holdout60.csv"), append: false);
            csvHoldout.WriteLine("Batch,ShieldConfig,Policy,Seed,Makespan,Throughput,Completed,InterventionRate,ViolationRate,NoProgressCount,WaitFallbacks,ForcedBypasses,Recoveries,DecisionMs,StrictShieldAborts,CertifiedContinuations,OutsideEnvelopeDecisions,ExecutedControllableDecisions");
            var holdoutPolicies = policies.Where(p => p.Name is "Static SMDP" or "Adversarial Worst-Q").ToArray();
            var holdoutConfigs = new List<(string Label, bool RunOnSlow, bool Passive, Func<IShield?> Factory)>
            {
                ("Unshielded (mon: eps=5%)", true, true, () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, nomCerts[2].Cert, 10)),
                ("Coupled eps=5%", true, false, () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, nomCerts[2].Cert, 10)),
                ("Coupled eps=20%", true, false, () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, nomCerts[4].Cert, 10))
            };
            var holdoutRows = CollectMcRows(holdoutPolicies, batch: 10, startSeed: 200, nSeeds: 60, holdoutConfigs, csvHoldout);
            ApplyHolmBonferroni(holdoutRows);
            PrintMcTable(output, "Exp (a) — Prespecified Independent Holdout Validation (b = 10, n = 60, fresh seeds 200..259)", holdoutRows, 60, 200);
        }


        if (runHoldoutOnly)
        {
            using var csvHoldout = new StreamWriter(Path.Combine(outDir, "exp_a_holdout60_v3.csv"), append: false);
            csvHoldout.WriteLine("Batch,ShieldConfig,Policy,Seed,Makespan,Throughput,Completed,InterventionRate,ViolationRate,NoProgressCount,WaitFallbacks,ForcedBypasses,Recoveries,DecisionMs,StrictShieldAborts,CertifiedContinuations,OutsideEnvelopeDecisions,ExecutedControllableDecisions");
            var holdoutPolicies = policies.Where(p => p.Name is "Static SMDP" or "Adversarial Worst-Q").ToArray();
            var sidak17B10 = FmsFormalShieldFactory.BuildCoupledSidakCertificate(coupled, 10, 0.95, horizonOpsOverride: 10 * 17);
            var holdoutConfigs = new List<(string Label, bool RunOnSlow, bool Passive, Func<IShield?> Factory)>
            {
                ("Unshielded (mon: eps=5%)", true, true, () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, nomCerts[2].Cert, 10)),
                ("Coupled eps=5% (StrictAbort)", true, false, () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, nomCerts[2].Cert, 10)),
                ("Coupled eps=20% (StrictAbort)", true, false, () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, nomCerts[4].Cert, 10)),
                ("Sidak Q95 (b=10; 17b full)", true, false, () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, sidak17B10, 10)),
                ("T5c Sensitivity Q95 (b=10; 14b)", true, false, () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, redHorB10, 10))
            };
            // Prespecified fresh seeds 300..359 (durSeed = 300+i, polSeed = 1300+i), zero bypass (StrictAbort default!)
            var holdoutRows = CollectMcRows(holdoutPolicies, batch: 10, startSeed: 300, nSeeds: 60, holdoutConfigs, csvHoldout);
            ApplyHolmBonferroni(holdoutRows);
            PrintMcTable(output, "Exp (a) v3 — Prespecified Zero-Bypass StrictAbort Holdout (b = 10, n = 60, fresh seeds 300..359, API review/topic4-fixes 7c6751e)", holdoutRows, 60, 300);
        }

        if (runV4Holdout)
        {
            var strongPolicies = policies.Where(p => p.Name is "Static W-MVI (gc=0.9999)" or "Static MVI" or "Static SMDP" or "Adversarial Worst-Q").ToArray();
            var sidak17B10 = FmsFormalShieldFactory.BuildCoupledSidakCertificate(coupled, 10, 0.95, horizonOpsOverride: 10 * 17);
            var holdoutConfigs = new List<(string Label, bool RunOnSlow, bool Passive, Func<IShield?> Factory)>
            {
                ("Unshielded (mon: eps=5%)", true, true, () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, nomCerts[2].Cert, 10)),
                ("Coupled eps=5% (CertifiedContinuation)", true, false, () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, nomCerts[2].Cert, 10)),
                ("Coupled eps=20% (CertifiedContinuation)", true, false, () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, nomCerts[4].Cert, 10)),
                ("Sidak Q95 (b=10; 17b full)", true, false, () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, sidak17B10, 10)),
                ("T5c ratio screening Q95 (b=10; 14b)", true, false, () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, redHorB10, 10))
            };
            foreach (int startSeed in new[] { 300, 400 })
            {
                string csvName = $"holdout60_v4_seeds{startSeed}_{startSeed + 59}.csv";
                string csvPath = Path.Combine(outDir, csvName);
                if (File.Exists(csvPath)) throw new IOException($"Refusing to overwrite {csvPath}");
                using var csvHoldout = new StreamWriter(csvPath, append: false);
                csvHoldout.WriteLine("Batch,ShieldConfig,Policy,Seed,Makespan,Throughput,Completed,InterventionRate,ViolationRate,NoProgressCount,WaitFallbacks,ForcedBypasses,Recoveries,DecisionMs,StrictShieldAborts,CertifiedContinuations,OutsideEnvelopeDecisions,ExecutedControllableDecisions");
                var holdoutRows = CollectMcRows(strongPolicies, batch: 10, startSeed: startSeed, nSeeds: 60, holdoutConfigs, csvHoldout);
                ApplyHolmBonferroni(holdoutRows);
                PrintMcTable(output, $"Holdout v4 CertifiedContinuation (b = 10, n = 60, seeds {startSeed}..{startSeed + 59}, API review/topic4-fixes 260a784, zero bypass)", holdoutRows, 60, startSeed);
            }
        }

        // Experiment (c): Strong Regime Shifts & One-Shot Breakdowns (b = 10) — Deterministic + Stochastic MC30
        if (runC)
        {
            using var csvC = new StreamWriter(Path.Combine(outDir, "exp_c_regimes.csv"), append: false);
            csvC.WriteLine("Scenario,Mode,ShieldConfig,Policy,Seed,Makespan,Throughput,Completed,InterventionRate,ViolationRate,NoProgressCount,WaitFallbacks,ForcedBypasses,AffectedOps");

            var t4Split05 = FmsFormalShieldFactory.BuildCoupledNominalCertificate(coupled, 0.05, testSlack: 0.0, claimSlack: 0.5);
            var t4Split10 = FmsFormalShieldFactory.BuildCoupledNominalCertificate(coupled, 0.05, testSlack: 0.0, claimSlack: 1.0);
            var regimeShields = new (string Label, bool Passive, Func<IShield?> Factory)[]
            {
                ("Unshielded (mon: eps=5% Single)", true, () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, nomCerts[2].Cert, 10)),
                ("Unshielded (mon: T4 kc=0.5)", true, () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, t4Split05, 10)),
                ("Coupled eps=5% (Single)", false, () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, nomCerts[2].Cert, 10)),
                ("T4 Split (kt=0; kc=0.5)", false, () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, t4Split05, 10)),
                ("T4 Split (kt=0; kc=1.0)", false, () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, t4Split10, 10)),
                ("Sidak Q95 (b=10)", false, () => FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, sidakB10[1].Cert, 10))
            };

            var regimePolicies = policies.Where(p => p.Name is "Static W-MVI (gc=0.9999)" or "Static SMDP" or "ASMDP Dur" or "FIFO (Weak)" or "Adversarial Worst-Q").ToArray();
            RunExpCSection(output, fms, regimePolicies, regimeShields, csvC);
        }

        // Experiment (b): Shield inside Tabular Q-Learning from Episode 0 (b = 2, n = 30 training seeds, 2x2 factorial eval)
        if (runB)
        {
            using var csvBTrain = new StreamWriter(Path.Combine(outDir, "exp_b_rl_training.csv"), append: false);
            csvBTrain.WriteLine("TrainConfig,TrainSeed,Episode,Makespan,Completed,InterventionRate,ViolationRate,NoProgressCount,WaitFallbacks,ForcedBypasses");
            using var csvBEval = new StreamWriter(Path.Combine(outDir, "exp_b_rl_eval.csv"), append: false);
            csvBEval.WriteLine("TrainConfig,EvalConfig,TrainSeed,EvalSeed,Makespan,Completed,InterventionRate,ViolationRate,WaitFallbacks,ForcedBypasses");

            var nomB2Eps5 = FmsFormalShieldFactory.BuildCoupledNominalCertificate(coupled, 0.05);
            RunExpBTabularQLearning(output, fms, model, coupled, nomB2Eps5, csvBTrain, csvBEval);
        }
#endif
        return 0;
    }

    private sealed class McRowResult
    {
        public int Batch;
        public string Policy = "";
        public string ShieldConfig = "";
        public bool IsBaseline;
        public double Mean, Sd, Es95, Throughput;
        public double IntervRate, ViolRate;
        public int Blocks, NoProg, ForcedBypasses;
        public int WaitFallbacks;
        public int StrictAborts, CertifiedContinuations, OutsideEnvelopeDecisions, ExecutedControllableDecisions;
        public double DiffMean, DiffHalfCi, TP, SignP, WilcoxonP, HolmTP = 1.0, HolmSignP = 1.0, HolmWilcP = 1.0;
        public int Wins, Ties, Losses;
    }

    private static List<McRowResult> CollectMcRows(
        (string Name, bool IsSlowAdaptive, Func<int, int, IDurationModel?, Random?, Func<AbstractEvent, int, float>?, IShield?, ShieldRunMetrics?, bool, (TimedSequence Seq, double Mk)> Run)[] policies,
        int batch,
        int startSeed,
        int nSeeds,
        IReadOnlyList<(string Label, bool RunOnSlow, bool Passive, Func<IShield?> Factory)> configs,
        StreamWriter csv)
    {
        var dm = new TruncatedNormalDurationModel(0.35f, 0.2f, 3.0f);
        var rows = new List<McRowResult>();
        double tCrit = nSeeds == 60 ? TCrit59 : TCrit29;

        foreach (var (pName, isSlow, run) in policies)
        {
            double[]? unshieldedMks = null;
            foreach (var (cfgLabel, runOnSlow, passive, shieldFactory) in configs)
            {
                if (isSlow && !runOnSlow) continue;
                bool isBaseline = passive;

                var mks = new double[nSeeds];
                var intervs = new double[nSeeds];
                var viols = new double[nSeeds];
                var noProgs = new int[nSeeds];
                var waits = new int[nSeeds];
                var byps = new int[nSeeds];
                var recs = new int[nSeeds];
                var decMs = new double[nSeeds];
                var completed = new bool[nSeeds];
                var aborts = new int[nSeeds];
                var conts = new int[nSeeds];
                var outside = new int[nSeeds];
                var executed = new int[nSeeds];

                Parallel.For(0, nSeeds, i =>
                {
                    int durSeed = startSeed + i;
                    int polSeed = 1000 + startSeed + i;
                    IShield? shield = shieldFactory();
                    var metrics = new ShieldRunMetrics();
                    var (seq, mk) = run(batch, polSeed, dm, new Random(durSeed), null, shield, metrics, passive);
                    completed[i] = seq.Completed;
                    mks[i] = mk;
                    intervs[i] = metrics.InterventionRate;
                    viols[i] = metrics.ViolationRate;
                    noProgs[i] = metrics.NoProgressRejections;
                    waits[i] = metrics.WaitFallbacks;
                    byps[i] = metrics.ForcedBypasses;
                    decMs[i] = metrics.TotalDecisionMilliseconds;
                    aborts[i] = metrics.StrictShieldAborts;
                    conts[i] = metrics.CertifiedContinuations;
                    outside[i] = metrics.OutsideEnvelopeDecisions;
                    executed[i] = metrics.ExecutedControllableDecisions;
#if HAS_ULTRADES_MAXPLUS
                    if (shield is UltraDesMaxPlusShieldAdapter ad) recs[i] = ad.RecoveryCount;
#endif
                });

                for (int i = 0; i < nSeeds; i++)
                {
                    csv.WriteLine(string.Join(",",
                        batch.ToString(CultureInfo.InvariantCulture),
                        CsvEscape(cfgLabel),
                        CsvEscape(pName),
                        (startSeed + i).ToString(CultureInfo.InvariantCulture),
                        mks[i].ToString("F6", CultureInfo.InvariantCulture),
                        (batch / mks[i]).ToString("F8", CultureInfo.InvariantCulture),
                        completed[i].ToString(),
                        intervs[i].ToString("F6", CultureInfo.InvariantCulture),
                        viols[i].ToString("F6", CultureInfo.InvariantCulture),
                        noProgs[i].ToString(CultureInfo.InvariantCulture),
                        waits[i].ToString(CultureInfo.InvariantCulture),
                        byps[i].ToString(CultureInfo.InvariantCulture),
                        recs[i].ToString(CultureInfo.InvariantCulture),
                        decMs[i].ToString("F4", CultureInfo.InvariantCulture),
                        aborts[i].ToString(CultureInfo.InvariantCulture),
                        conts[i].ToString(CultureInfo.InvariantCulture),
                        outside[i].ToString(CultureInfo.InvariantCulture),
                        executed[i].ToString(CultureInfo.InvariantCulture)));
                }

                if (isBaseline) unshieldedMks = mks;

                double mean = mks.Average();
                double sd = Math.Sqrt(mks.Sum(v => (v - mean) * (v - mean)) / (nSeeds - 1));
                var row = new McRowResult
                {
                    Batch = batch,
                    Policy = pName,
                    ShieldConfig = cfgLabel,
                    IsBaseline = isBaseline,
                    Mean = mean,
                    Sd = sd,
                    Es95 = ComputeEmpiricalES(mks, 0.95),
                    Throughput = mks.Average(v => batch / v),
                    IntervRate = intervs.Average(),
                    ViolRate = viols.Average(),
                    Blocks = completed.Count(c => !c),
                    NoProg = noProgs.Sum(),
                    ForcedBypasses = byps.Sum(),
                    WaitFallbacks = waits.Sum(),
                    StrictAborts = aborts.Sum(),
                    CertifiedContinuations = conts.Sum(),
                    OutsideEnvelopeDecisions = outside.Sum(),
                    ExecutedControllableDecisions = executed.Sum()
                };

                if (!isBaseline && unshieldedMks is not null && row.Blocks == 0)
                {
                    var diffs = new double[nSeeds];
                    for (int i = 0; i < nSeeds; i++)
                    {
                        diffs[i] = mks[i] - unshieldedMks[i];
                        if (diffs[i] < -1e-6) row.Wins++;
                        else if (diffs[i] > 1e-6) row.Losses++;
                        else row.Ties++;
                    }
                    row.DiffMean = diffs.Average();
                    double dSd = Math.Sqrt(diffs.Sum(d => (d - row.DiffMean) * (d - row.DiffMean)) / (nSeeds - 1));
                    row.DiffHalfCi = tCrit * dSd / Math.Sqrt(nSeeds);
                    row.TP = TwoSidedPairedTTestP(diffs);
                    row.SignP = TwoSidedSignTestP(row.Wins, row.Losses);
                    row.WilcoxonP = TwoSidedWilcoxonSignedRankP(diffs);
                }
                rows.Add(row);
            }
        }
        return rows;
    }

    private static void ApplyHolmBonferroni(List<McRowResult> rows)
    {
        var nonBase = rows.Where(r => !r.IsBaseline && r.Blocks == 0).ToList();
        static void Adjust(List<McRowResult> list, Func<McRowResult, double> getP, Action<McRowResult, double> setAdj)
        {
            var ordered = list.OrderBy(getP).ToList();
            int m = ordered.Count;
            double runMax = 0.0;
            for (int i = 0; i < m; i++)
            {
                double adj = Math.Min(1.0, (m - i) * getP(ordered[i]));
                if (adj > runMax) runMax = adj;
                setAdj(ordered[i], runMax);
            }
        }
        Adjust(nonBase, r => r.TP, (r, v) => r.HolmTP = v);
        Adjust(nonBase, r => r.SignP, (r, v) => r.HolmSignP = v);
        Adjust(nonBase, r => r.WilcoxonP, (r, v) => r.HolmWilcP = v);
    }

    private static void PrintMcTable(TextWriter output, string title, List<McRowResult> rows, int nSeeds, int startSeed)
    {
        output.WriteLine($"## {title} (n = {nSeeds}, seeds {startSeed}..{startSeed + nSeeds - 1}, TruncatedNormal CV=0.35 on [0.2, 3.0], Exact Empirical ES95)");
        output.WriteLine("| Policy | Shield Config | Makespan (Mean +- SD) | ES95 | Throughput (b/s) | Interv. % | Viol. % | Incomplete/Wait/Byp | StrictAborts | Continuations | OutsideEnv decisions | OutsideEnv rate | Paired Diff vs Unshielded (95% t-CI) | W/T/L | t p (Holm) | Sign p (Holm) | Wilc p (Holm) |");
        output.WriteLine("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
        foreach (var r in rows)
        {
            bool inc = r.Blocks > 0;
            string mkStr = inc ? "INCOMPLETE" : string.Create(CultureInfo.InvariantCulture, $"{r.Mean:F2} +- {r.Sd:F2}");
            string esStr = inc ? "-" : string.Create(CultureInfo.InvariantCulture, $"{r.Es95:F2}");
            string tpStr = inc ? "-" : string.Create(CultureInfo.InvariantCulture, $"{r.Throughput:F5}");
            string diffStr = r.IsBaseline ? "baseline" : (inc
                ? string.Create(CultureInfo.InvariantCulture, $"INCOMPLETE ({r.Blocks} strict aborts)")
                : string.Create(CultureInfo.InvariantCulture,
                    $"{r.DiffMean:+0.00;-0.00;0.00} [{r.DiffMean - r.DiffHalfCi:+0.00;-0.00;0.00}, {r.DiffMean + r.DiffHalfCi:+0.00;-0.00;0.00}]"));
            string wtlStr = (r.IsBaseline || inc) ? "-" : $"{r.Wins}/{r.Ties}/{r.Losses}";
            string pT = (r.IsBaseline || inc) ? "-" : string.Create(CultureInfo.InvariantCulture, $"{r.TP:F4} ({r.HolmTP:F4})");
            string pSign = (r.IsBaseline || inc) ? "-" : string.Create(CultureInfo.InvariantCulture, $"{r.SignP:F4} ({r.HolmSignP:F4})");
            string pWilc = (r.IsBaseline || inc) ? "-" : string.Create(CultureInfo.InvariantCulture, $"{r.WilcoxonP:F4} ({r.HolmWilcP:F4})");
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"| {r.Policy} | {r.ShieldConfig} | {mkStr} | {esStr} | {tpStr} | {100.0 * r.IntervRate:F2}% | {100.0 * r.ViolRate:F2}% | {r.Blocks}/{r.WaitFallbacks}/{r.ForcedBypasses} | {r.StrictAborts} | {r.CertifiedContinuations} | {r.OutsideEnvelopeDecisions} | {(r.ExecutedControllableDecisions == 0 ? 0.0 : 100.0 * r.OutsideEnvelopeDecisions / r.ExecutedControllableDecisions):F2}% | {diffStr} | {wtlStr} | {pT} | {pSign} | {pWilc} |"));
        }
        output.WriteLine();
    }

    private static void RunExpCSection(
        TextWriter output,
        FlexibleManufacturingSystem fms,
        (string Name, bool IsSlowAdaptive, Func<int, int, IDurationModel?, Random?, Func<AbstractEvent, int, float>?, IShield?, ShieldRunMetrics?, bool, (TimedSequence Seq, double Mk)> Run)[] policies,
        (string Label, bool Passive, Func<IShield?> Factory)[] shields,
        StreamWriter csv)
    {
        var nomDurs = fms.InitialScheduler.TimeTable
            .SelectMany(kv => kv.Value)
            .GroupBy(pair => pair.Item1.ToString() ?? string.Empty)
            .ToDictionary(g => g.Key, g => g.First().Item2, StringComparer.Ordinal);

        // FMS has 21 uncontrollable completions per batch; batch 2 starts at obs >= 21.
        const int UncontrollablesPerBatch = 21;
        Func<(Func<AbstractEvent, int, float> Override, Func<int> GetHits)> SlowdownFactory(string[] endLabels, float mult) => () =>
        {
            int hits = 0;
            return ((ev, obs) =>
            {
                if (obs >= UncontrollablesPerBatch && endLabels.Contains(ev.ToString()) && nomDurs.TryGetValue(ev.ToString() ?? "", out float d))
                {
                    hits++;
                    return d * mult;
                }
                return -1f;
            }, () => hits);
        };

        // Strict per-run one-shot breakdown on the first occurrence of endLabel from batch 2 (obs >= 21)
        Func<(Func<AbstractEvent, int, float> Override, Func<int> GetHits)> OneShotBreakdownFactory(string endLabel, float extraSeconds) => () =>
        {
            int hits = 0;
            return ((ev, obs) =>
            {
                if (hits == 0 && obs >= UncontrollablesPerBatch && ev.ToString() == endLabel && nomDurs.TryGetValue(endLabel, out float d))
                {
                    hits++;
                    return d + extraSeconds;
                }
                return -1f;
            }, () => hits);
        };

        string[] robotEnds = ["32", "34", "36", "38", "30"];
        string[] millEnds = ["52", "54"];
        var scenarios = new (string Name, bool RunMc30, Func<(Func<AbstractEvent, int, float> Override, Func<int> GetHits)> OverrideFactory)[]
        {
            ("Robot 1.5x (b2+)", true, SlowdownFactory(robotEnds, 1.5f)),
            ("Robot 2.0x (b2+)", false, SlowdownFactory(robotEnds, 2.0f)),
            ("Robot 2.5x (b2+)", false, SlowdownFactory(robotEnds, 2.5f)),
            ("Mill 1.5x (b2+)", false, SlowdownFactory(millEnds, 1.5f)),
            ("Mill 2.0x (b2+)", false, SlowdownFactory(millEnds, 2.0f)),
            ("Mill 2.5x (b2+)", true, SlowdownFactory(millEnds, 2.5f)),
            ("Robot Breakdown +80s (one-shot)", false, OneShotBreakdownFactory("32", 80f)),
            ("Robot Breakdown +115s (one-shot)", true, OneShotBreakdownFactory("32", 115f)),
            ("Robot Breakdown +150s (one-shot)", false, OneShotBreakdownFactory("32", 150f))
        };

        output.WriteLine("## Exp (c.1) — Deterministic Stress Tests (b = 10, One-Shot Breakdowns, Explicit Single vs T4 Claim-Envelope Monitoring)");
        output.WriteLine("- Note: T4 Split keeps TestSlack=0 (identical action filter to Single) and relaxes ClaimSlack (monitoring/reporting envelope). Unshielded is passively monitored under both envelopes for fair comparison.");
        output.WriteLine("| Scenario | Policy | Shield Config | Makespan | Throughput (b/s) | Interv. % | Viol. % | Blk/NoProg/Byp | Delta vs Unshielded |");
        output.WriteLine("|---|---|---|---:|---:|---:|---:|---:|---:|");

        foreach (var (sName, _, ovFactory) in scenarios)
        {
            foreach (var (pName, _, run) in policies)
            {
                double uMk = 0;
                foreach (var (cfgLabel, passive, factory) in shields)
                {
                    var sh = factory();
                    var met = new ShieldRunMetrics();
                    var (ov, getHits) = ovFactory();
                    var (seq, mk) = run(10, 1000, null, new Random(42), ov, sh, met, passive);
                    if (cfgLabel == shields[0].Label) uMk = mk;
                    int blk = seq.Completed ? 0 : 1;
                    string mkStrC1 = seq.Completed ? string.Create(CultureInfo.InvariantCulture, $"{mk:F2}") : "INCOMPLETE";
                    string tpStrC1 = seq.Completed ? string.Create(CultureInfo.InvariantCulture, $"{10.0 / mk:F5}") : "-";
                    string dStr = !seq.Completed ? "INCOMPLETE (strict abort)" : (passive ? "baseline" : string.Create(CultureInfo.InvariantCulture, $"{mk - uMk:+0.00;-0.00;0.00}"));
                    output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                        $"| {sName} | {pName} | {cfgLabel} | {mkStrC1} | {tpStrC1} | {100.0 * met.InterventionRate:F2}% | {100.0 * met.ViolationRate:F2}% | {blk}/{met.NoProgressRejections}/{met.ForcedBypasses} | {dStr} |"));
                    csv.WriteLine(string.Join(",",
                        CsvEscape(sName), "Det", CsvEscape(cfgLabel), CsvEscape(pName), "42",
                        mk.ToString("F6", CultureInfo.InvariantCulture),
                        (10.0 / mk).ToString("F8", CultureInfo.InvariantCulture),
                        seq.Completed.ToString(),
                        met.InterventionRate.ToString("F6", CultureInfo.InvariantCulture),
                        met.ViolationRate.ToString("F6", CultureInfo.InvariantCulture),
                        met.NoProgressRejections.ToString(CultureInfo.InvariantCulture),
                        met.WaitFallbacks.ToString(CultureInfo.InvariantCulture),
                        met.ForcedBypasses.ToString(CultureInfo.InvariantCulture),
                        getHits().ToString(CultureInfo.InvariantCulture)));
                }
            }
        }
        output.WriteLine();

        // Exp (c.2): Stochastic MC30 on representative disruptions (Robot 1.5x, Mill 2.5x, Breakdown +115s)
        var dm = new TruncatedNormalDurationModel(0.35f, 0.2f, 3.0f);
        var mcPolicies = policies.Where(p => p.Name is "Static SMDP" or "Adversarial Worst-Q").ToArray();
        var mcShields = shields.Where(s => s.Label is "Unshielded (mon: eps=5% Single)" or "Unshielded (mon: T4 kc=0.5)" or "Coupled eps=5% (Single)" or "T4 Split (kt=0; kc=0.5)").ToArray();

        output.WriteLine("## Exp (c.2) — Stochastic Disruption MC30 (b = 10, n = 30, seeds 100..129, CV=0.35 + Shock)");
        output.WriteLine("| Scenario | Policy | Shield Config | Makespan (Mean +- SD) | ES95 | Interv. % | Viol. % | Blk/NoProg/Byp | Paired Diff vs Unshielded (95% t-CI) | W/T/L | Sign p |");
        output.WriteLine("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|");

        foreach (var (sName, runMc, ovFactory) in scenarios)
        {
            if (!runMc) continue;
            foreach (var (pName, _, run) in mcPolicies)
            {
                double[]? uMks = null;
                foreach (var (cfgLabel, passive, factory) in mcShields)
                {
                    var mks = new double[30];
                    var intervs = new double[30];
                    var viols = new double[30];
                    var noProgs = new int[30];
                    var waits = new int[30];
                    var byps = new int[30];
                    var hitsArr = new int[30];
                    var comp = new bool[30];

                    Parallel.For(0, 30, i =>
                    {
                        var sh = factory();
                        var met = new ShieldRunMetrics();
                        var (ov, getHits) = ovFactory();
                        var (seq, mk) = run(10, 1000 + i, dm, new Random(100 + i), ov, sh, met, passive);
                        mks[i] = mk;
                        comp[i] = seq.Completed;
                        intervs[i] = met.InterventionRate;
                        viols[i] = met.ViolationRate;
                        noProgs[i] = met.NoProgressRejections;
                        waits[i] = met.WaitFallbacks;
                        byps[i] = met.ForcedBypasses;
                        hitsArr[i] = getHits();
                    });

                    for (int i = 0; i < 30; i++)
                    {
                        csv.WriteLine(string.Join(",",
                            CsvEscape(sName), "MC30", CsvEscape(cfgLabel), CsvEscape(pName),
                            (100 + i).ToString(CultureInfo.InvariantCulture),
                            mks[i].ToString("F6", CultureInfo.InvariantCulture),
                            (10.0 / mks[i]).ToString("F8", CultureInfo.InvariantCulture),
                            comp[i].ToString(),
                            intervs[i].ToString("F6", CultureInfo.InvariantCulture),
                            viols[i].ToString("F6", CultureInfo.InvariantCulture),
                            noProgs[i].ToString(CultureInfo.InvariantCulture),
                            waits[i].ToString(CultureInfo.InvariantCulture),
                            byps[i].ToString(CultureInfo.InvariantCulture),
                            hitsArr[i].ToString(CultureInfo.InvariantCulture)));
                    }

                    if (cfgLabel == mcShields[0].Label) uMks = mks;
                    double mean = mks.Average();
                    double sd = Math.Sqrt(mks.Sum(v => (v - mean) * (v - mean)) / 29.0);
                    double es95 = ComputeEmpiricalES(mks, 0.95);
                    string diffStr = passive ? "baseline" : (comp.Any(c => !c) ? $"INCOMPLETE ({comp.Count(c => !c)} strict aborts)" : "baseline"), wtlStr = "-", pStr = "-";
                    if (!passive && uMks is not null && comp.All(c => c))
                    {
                        int w = 0, t = 0, l = 0;
                        var diffs = new double[30];
                        for (int i = 0; i < 30; i++)
                        {
                            diffs[i] = mks[i] - uMks[i];
                            if (diffs[i] < -1e-6) w++; else if (diffs[i] > 1e-6) l++; else t++;
                        }
                        double dM = diffs.Average();
                        double dS = Math.Sqrt(diffs.Sum(d => (d - dM) * (d - dM)) / 29.0);
                        double half = TCrit29 * dS / Math.Sqrt(30.0);
                        diffStr = string.Create(CultureInfo.InvariantCulture, $"{dM:+0.00;-0.00;0.00} [{dM - half:+0.00;-0.00;0.00}, {dM + half:+0.00;-0.00;0.00}]");
                        wtlStr = $"{w}/{t}/{l}";
                        pStr = string.Create(CultureInfo.InvariantCulture, $"{TwoSidedSignTestP(w, l):F4}");
                    }
                    bool c2Inc = comp.Any(c => !c);
                    string c2Mk = c2Inc ? "INCOMPLETE" : string.Create(CultureInfo.InvariantCulture, $"{mean:F2} +- {sd:F2}");
                    string c2Es = c2Inc ? "-" : string.Create(CultureInfo.InvariantCulture, $"{es95:F2}");
                    output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                        $"| {sName} | {pName} | {cfgLabel} | {c2Mk} | {c2Es} | {100.0 * intervs.Average():F2}% | {100.0 * viols.Average():F2}% | {comp.Count(c => !c)}/{noProgs.Sum()}/{byps.Sum()} | {diffStr} | {wtlStr} | {pStr} |"));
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
        StreamWriter csvTrain,
        StreamWriter csvEval)
    {
        const int batch = 2;
        const int episodes = 100;
        const int nSeeds = 30;
        const int nEvalSeeds = 30;
        var dm = new TruncatedNormalDurationModel(0.35f, 0.2f, 3.0f);
        var table = fms.Transitions;
        var eventToId = new Dictionary<AbstractEvent, int>(model.Events.Length);
        for (int i = 0; i < model.Events.Length; i++) eventToId[model.Events[i]] = i;

        var trainConfigs = new (string Label, bool Shielded)[]
        {
            ("Unshielded Q-Learning", false),
            ("Shielded Q-Learning (eps=5%; masked target)", true)
        };

        // Store per-seed greedy evaluation means for 2x2 paired training-seed-level inference
        var evalSeedMeans = new Dictionary<(string Train, string Eval), double[]>();
        var evalAllMks = new Dictionary<(string Train, string Eval), double[]>();
        var evalAllViols = new Dictionary<(string Train, string Eval), double[]>();
        var evalBlocks = new Dictionary<(string Train, string Eval), int>();

        output.WriteLine("## Exp (b.1) — Shield Inside Tabular Q-Learning Training (FMS b = 2, n = 30 training seeds x 100 episodes, Masked Bellman Target)");
        output.WriteLine("| Train Config | Ep 1-20 | Ep 21-50 | Ep 51-100 | Train ES95 | Train ES99 | Interv. % | Viol. % (eps=5% env) | Blk/NoProg/Byp |");
        output.WriteLine("|---|---:|---:|---:|---:|---:|---:|---:|---:|");

        foreach (var (cfgLabel, isShielded) in trainConfigs)
        {
            var trainMks = new double[nSeeds, episodes];
            var trainComp = new bool[nSeeds, episodes];
            var trainInterv = new double[nSeeds, episodes];
            var trainViol = new double[nSeeds, episodes];
            var trainNoProg = new int[nSeeds, episodes];
            var trainWaits = new int[nSeeds, episodes];
            var trainByp = new int[nSeeds, episodes];

            var evalUnshMks = new double[nSeeds, nEvalSeeds];
            var evalUnshComp = new bool[nSeeds, nEvalSeeds];
            var evalUnshViol = new double[nSeeds, nEvalSeeds];
            var evalShMks = new double[nSeeds, nEvalSeeds];
            var evalShComp = new bool[nSeeds, nEvalSeeds];
            var evalShInterv = new double[nSeeds, nEvalSeeds];
            var evalShViol = new double[nSeeds, nEvalSeeds];
            var evalShWaits = new int[nSeeds, nEvalSeeds];
            var evalShByp = new int[nSeeds, nEvalSeeds];

            Parallel.For(0, nSeeds, s =>
            {
                var qTable = new Dictionary<(int StateId, int EventId), double>();
                var trainRng = new Random(500 + s);
                double alpha = 0.25, gammaQ = 0.99;

                for (int ep = 0; ep < episodes; ep++)
                {
                    double epsExplore = 0.40 * Math.Pow(0.975, ep);
                    // Always attach monitor adapter so Unshielded violations are measured against the exact same eps=5% envelope
                    var shield = FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, certEps5, batch);
                    var metrics = new ShieldRunMetrics();
                    var durRng = new Random(2000 + s * 1000 + ep);

                    var state = fms.InitialState;
                    var scheduler = fms.InitialScheduler;
                    var remaining = fms.InitialRestrition(batch);
                    var shieldState = new ShieldState(state, new double[8], new int[8], 0, 0.0, false);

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
                        bool hasUnctrl = scheduler.ActiveClocks.Any(kv => !kv.Key.IsControllable && float.IsFinite(kv.Value));
                        shieldState = shieldState with { CurrentTime = scheduler.ElapsedTime, HasActiveUncontrollableTasks = hasUnctrl };

                        var feasibleCtrls = enabled.Keys.Where(e => e.IsControllable && timed.Contains(e) && remaining.CanFire(e)).ToArray();
                        AbstractEvent? chosen = null;
                        List<AbstractEvent>? allowedForTarget = null;

                        if (feasibleCtrls.Length > 0)
                        {
                            AbstractEvent[] ordered = trainRng.NextDouble() < epsExplore
                                ? feasibleCtrls.OrderBy(_ => trainRng.NextDouble()).ToArray()
                                : feasibleCtrls.OrderByDescending(e => qTable.GetValueOrDefault((sId, eventToId[e]), 0.0)).ToArray();

                            if (!isShielded)
                            {
                                chosen = ordered[0];
                            }
                            else
                            {
                                metrics.TotalDecisions++;
                                allowedForTarget = [];
                                for (int k = 0; k < ordered.Length; k++)
                                {
                                    var dec = shield.Evaluate(shieldState, ordered[k]);
                                    if (dec.Allowed)
                                    {
                                        allowedForTarget.Add(ordered[k]);
                                        if (chosen is null)
                                        {
                                            chosen = ordered[k];
                                            if (dec.Verdict == ShieldVerdict.AllowedOutsideEnvelope
                                                || !double.IsFinite(dec.EnvelopeExcess)
                                                || dec.EnvelopeExcess > 1e-9)
                                                metrics.OutsideEnvelopeDecisions++;
                                        }
                                    }
                                    else
                                    {
                                        if (k == 0) metrics.Interventions++;
                                        if (dec.Verdict == ShieldVerdict.DeniedNoProgress) metrics.NoProgressRejections++;
                                    }
                                }
                            }
                        }

                        if (chosen is null)
                        {
                            chosen = enabled.Keys.Where(e => !e.IsControllable && timed.Contains(e))
                                .OrderBy(e => scheduler[e]).ThenBy(e => e.ToString(), StringComparer.Ordinal).FirstOrDefault();
                            if (chosen is not null && feasibleCtrls.Length > 0 && isShielded)
                                metrics.WaitFallbacks++;
                            if (chosen is null && feasibleCtrls.Length > 0)
                            {
                                if (isShielded && ActiveEmptyMaskPolicy == ShieldEmptyMaskPolicy.CertifiedContinuation
                                    && shield.TryCertifiedContinuation(shieldState, feasibleCtrls, out var continuation, out bool outside)
                                    && continuation is not null && enabled.ContainsKey(continuation) && continuation.IsControllable
                                    && timed.Contains(continuation) && remaining.CanFire(continuation))
                                {
                                    chosen = continuation;
                                    metrics.CertifiedContinuations++;
                                    if (outside) metrics.OutsideEnvelopeDecisions++;
                                    allowedForTarget = [continuation];
                                }
                                else if (isShielded)
                                {
                                    metrics.StrictShieldAborts++;
                                    break; // zero bypass: never execute or bootstrap a prohibited action
                                }
                                else
                                {
                                    chosen = feasibleCtrls[0];
                                }
                            }
                        }
                        if (chosen is null) break;

                        double prevElapsed = scheduler.ElapsedTime;
                        scheduler = scheduler.Update(chosen, dm, durRng);
                        state = enabled[chosen];
                        if (chosen.IsControllable) remaining = remaining.Update(chosen);

                        shieldState = shield.Advance(shieldState, chosen, null, null, state, scheduler.ElapsedTime, null);
                        if (!chosen.IsControllable)
                        {
                            var mon = shield.Monitor(shieldState, chosen);
                            metrics.Checkpoints++;
                            if (mon.EnvelopeExcess > 1e-6) metrics.EnvelopeViolations++;
                        }

                        // Masked Bellman target during shielded training (never bootstraps over prohibited actions)
                        if (chosen.IsControllable && sId >= 0)
                        {
                            if (prevSId >= 0 && prevEvId >= 0)
                            {
                                double r = -(prevElapsed - prevTime);
                                // Under shielded training: bootstrap over shield-allowed actions; on an empty-mask liveness fallback, bootstrap only over the single executed fallback action (never over unexecuted prohibited actions).
                                IReadOnlyList<AbstractEvent> targetPool = !isShielded
                                    ? feasibleCtrls
                                    : (allowedForTarget is { Count: > 0 } ? allowedForTarget : new[] { chosen });
                                double maxNext = targetPool.Count > 0
                                    ? targetPool.Max(e => qTable.GetValueOrDefault((sId, eventToId[e]), 0.0))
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

                    trainMks[s, ep] = scheduler.ElapsedTime;
                    trainComp[s, ep] = completed;
                    trainInterv[s, ep] = metrics.InterventionRate;
                    trainViol[s, ep] = metrics.ViolationRate;
                    trainNoProg[s, ep] = metrics.NoProgressRejections;
                    trainWaits[s, ep] = metrics.WaitFallbacks;
                    trainByp[s, ep] = metrics.ForcedBypasses;
                }

                // 2x2 Factorial Greedy Evaluation on 30 MC test seeds (100..129): Eval Unshielded AND Eval Shielded (eps=5%)
                Func<AbstractState, IReadOnlyList<(AbstractEvent Event, double Value)>> greedyRank =
                    st =>
                    {
                        if (!table.TryGetValue(st, out var row)) return [];
                        int sId = model.TryGetIndex(st, out int idx) ? idx : -1;
                        return row.Keys.Where(e => e.IsControllable)
                            .Select(e => (e, sId >= 0 ? qTable.GetValueOrDefault((sId, eventToId[e]), 0.0) : 0.0))
                            .OrderByDescending(p => p.Item2).ToArray();
                    };

                for (int i = 0; i < nEvalSeeds; i++)
                {
                    var uMet = new ShieldRunMetrics();
                    var (uSeq, uMk) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(
                        fms, batch, greedyRank, dm, new Random(100 + i),
                        shield: FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, certEps5, batch),
                        shieldMetrics: uMet, passiveMonitorOnly: true, emptyMaskPolicy: ActiveEmptyMaskPolicy);
                    evalUnshMks[s, i] = uMk;
                    evalUnshComp[s, i] = uSeq.Completed;
                    evalUnshViol[s, i] = uMet.ViolationRate;

                    var sMet = new ShieldRunMetrics();
                    var (sSeq, sMk) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(
                        fms, batch, greedyRank, dm, new Random(100 + i),
                        shield: FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, certEps5, batch),
                        shieldMetrics: sMet, passiveMonitorOnly: false, emptyMaskPolicy: ActiveEmptyMaskPolicy);
                    evalShMks[s, i] = sMk;
                    evalShComp[s, i] = sSeq.Completed;
                    evalShInterv[s, i] = sMet.InterventionRate;
                    evalShViol[s, i] = sMet.ViolationRate;
                    evalShWaits[s, i] = sMet.WaitFallbacks;
                    evalShByp[s, i] = sMet.ForcedBypasses;
                }
            });

            var allTrain = new List<double>(nSeeds * episodes);
            var ep1_20 = new List<double>();
            var ep21_50 = new List<double>();
            var ep51_100 = new List<double>();
            double sumI = 0, sumV = 0;
            int totBlk = 0, totNp = 0, totByp = 0;

            for (int s = 0; s < nSeeds; s++)
            {
                for (int ep = 0; ep < episodes; ep++)
                {
                    double mk = trainMks[s, ep];
                    allTrain.Add(mk);
                    if (ep < 20) ep1_20.Add(mk); else if (ep < 50) ep21_50.Add(mk); else ep51_100.Add(mk);
                    sumI += trainInterv[s, ep];
                    sumV += trainViol[s, ep];
                    if (!trainComp[s, ep]) totBlk++;
                    totNp += trainNoProg[s, ep];
                    totByp += trainByp[s, ep];
                    csvTrain.WriteLine(string.Join(",",
                        CsvEscape(cfgLabel), s.ToString(CultureInfo.InvariantCulture), (ep + 1).ToString(CultureInfo.InvariantCulture),
                        mk.ToString("F6", CultureInfo.InvariantCulture), trainComp[s, ep].ToString(),
                        trainInterv[s, ep].ToString("F6", CultureInfo.InvariantCulture),
                        trainViol[s, ep].ToString("F6", CultureInfo.InvariantCulture),
                        trainNoProg[s, ep].ToString(CultureInfo.InvariantCulture),
                        trainWaits[s, ep].ToString(CultureInfo.InvariantCulture),
                        trainByp[s, ep].ToString(CultureInfo.InvariantCulture)));
                }
            }

            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"| {cfgLabel} | {ep1_20.Average():F2} | {ep21_50.Average():F2} | {ep51_100.Average():F2} | {ComputeEmpiricalES(allTrain.ToArray(), 0.95):F2} | {ComputeEmpiricalES(allTrain.ToArray(), 0.99):F2} | {100.0 * sumI / (nSeeds * episodes):F2}% | {100.0 * sumV / (nSeeds * episodes):F2}% | {totBlk}/{totNp}/{totByp} |"));

            void RecordEval(string evalLabel, double[,] mks, bool[,] comp, double[,]? interv, double[,] viol, int[,]? waits, int[,]? byp)
            {
                var seedMeans = new double[nSeeds];
                var pooled = new double[nSeeds * nEvalSeeds];
                var pooledV = new double[nSeeds * nEvalSeeds];
                int blk = 0;
                for (int s = 0; s < nSeeds; s++)
                {
                    double sm = 0;
                    for (int i = 0; i < nEvalSeeds; i++)
                    {
                        double mk = mks[s, i];
                        sm += mk;
                        pooled[s * nEvalSeeds + i] = mk;
                        pooledV[s * nEvalSeeds + i] = viol[s, i];
                        if (!comp[s, i]) blk++;
                        csvEval.WriteLine(string.Join(",",
                            CsvEscape(cfgLabel), CsvEscape(evalLabel),
                            s.ToString(CultureInfo.InvariantCulture), (100 + i).ToString(CultureInfo.InvariantCulture),
                            mk.ToString("F6", CultureInfo.InvariantCulture), comp[s, i].ToString(),
                            (interv is not null ? interv[s, i] : 0.0).ToString("F6", CultureInfo.InvariantCulture),
                            viol[s, i].ToString("F6", CultureInfo.InvariantCulture),
                            (waits is not null ? waits[s, i] : 0).ToString(CultureInfo.InvariantCulture),
                            (byp is not null ? byp[s, i] : 0).ToString(CultureInfo.InvariantCulture)));
                    }
                    seedMeans[s] = sm / nEvalSeeds;
                }
                evalSeedMeans[(cfgLabel, evalLabel)] = seedMeans;
                evalAllMks[(cfgLabel, evalLabel)] = pooled;
                evalAllViols[(cfgLabel, evalLabel)] = pooledV;
                evalBlocks[(cfgLabel, evalLabel)] = blk;
            }

            RecordEval("Eval Unshielded", evalUnshMks, evalUnshComp, null, evalUnshViol, null, null);
            RecordEval("Eval Shielded (eps=5%)", evalShMks, evalShComp, evalShInterv, evalShViol, evalShWaits, evalShByp);
        }
        output.WriteLine();

        // Print 2x2 Factorial Summary with Paired Training-Seed-Level Inference (n = 30 seeds)
        output.WriteLine("## Exp (b.2) — 2x2 Factorial Greedy Evaluation (n = 30 independent training seeds x 30 MC test seeds = 900 evals/cell)");
        output.WriteLine("| Train Config | Eval Config | Seed-Mean Makespan (Mean +- SD, n=30) | Pooled ES95 (n=900) | Viol. % (eps=5%) | Blocks | Paired Diff vs (Unsh/Unsh) [95% t-CI, n=30 seeds] | W/T/L | Sign p | Wilc p |");
        output.WriteLine("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|");

        var baseSeedMeans = evalSeedMeans[("Unshielded Q-Learning", "Eval Unshielded")];
        foreach (var (tr, _) in trainConfigs)
        {
            foreach (var ev in new[] { "Eval Unshielded", "Eval Shielded (eps=5%)" })
            {
                var sm = evalSeedMeans[(tr, ev)];
                double mean = sm.Average();
                double sd = Math.Sqrt(sm.Sum(v => (v - mean) * (v - mean)) / (nSeeds - 1));
                double es95 = ComputeEmpiricalES(evalAllMks[(tr, ev)], 0.95);
                double vRate = evalAllViols[(tr, ev)].Average();
                int blk = evalBlocks[(tr, ev)];
                bool isBase = tr == "Unshielded Q-Learning" && ev == "Eval Unshielded";

                string diffStr = "baseline", wtlStr = "-", pSign = "-", pWilc = "-";
                if (!isBase && blk > 0)
                {
                    diffStr = $"INCOMPLETE ({blk} strict aborts)";
                }
                else if (!isBase)
                {
                    var diffs = new double[nSeeds];
                    int w = 0, t = 0, l = 0;
                    for (int s = 0; s < nSeeds; s++)
                    {
                        diffs[s] = sm[s] - baseSeedMeans[s];
                        if (diffs[s] < -1e-6) w++; else if (diffs[s] > 1e-6) l++; else t++;
                    }
                    double dM = diffs.Average();
                    double dS = Math.Sqrt(diffs.Sum(d => (d - dM) * (d - dM)) / (nSeeds - 1));
                    double half = TCrit29 * dS / Math.Sqrt(nSeeds);
                    diffStr = string.Create(CultureInfo.InvariantCulture, $"{dM:+0.00;-0.00;0.00} [{dM - half:+0.00;-0.00;0.00}, {dM + half:+0.00;-0.00;0.00}]");
                    wtlStr = $"{w}/{t}/{l}";
                    pSign = string.Create(CultureInfo.InvariantCulture, $"{TwoSidedSignTestP(w, l):F4}");
                    pWilc = string.Create(CultureInfo.InvariantCulture, $"{TwoSidedWilcoxonSignedRankP(diffs):F4}");
                }
                string b2Mk = blk > 0 ? "INCOMPLETE" : string.Create(CultureInfo.InvariantCulture, $"{mean:F2} +- {sd:F2}");
                string b2Es = blk > 0 ? "-" : string.Create(CultureInfo.InvariantCulture, $"{es95:F2}");
                output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"| {tr} | {ev} | {b2Mk} | {b2Es} | {100.0 * vRate:F2}% | {blk} | {diffStr} | {wtlStr} | {pSign} | {pWilc} |"));
            }
        }
        output.WriteLine();
    }
#endif

    /// <summary>
    /// Exact continuous-tail Empirical Expected Shortfall (Rockafellar-Uryasev ES_alpha) with IEEE-754 boundary rounding.
    /// For tail mass m = round((1 - alpha) * n, 12), takes floor(m) largest values plus fractional weight (m - floor(m)) on the next value, divided by m.
    /// </summary>
    public static double ComputeEmpiricalES(double[] values, double alpha)
    {
        if (values.Length == 0) return 0.0;
        var sorted = (double[])values.Clone();
        Array.Sort(sorted);
        double tailMass = Math.Round((1.0 - alpha) * sorted.Length, 12);
        if (tailMass <= 0.0) return sorted[^1];
        if (tailMass >= sorted.Length) return sorted.Average();

        int full = (int)Math.Floor(tailMass);
        double frac = tailMass - full;
        double sum = 0.0;
        for (int i = sorted.Length - full; i < sorted.Length; i++)
            sum += sorted[i];
        if (frac > 1e-12 && sorted.Length - full - 1 >= 0)
            sum += frac * sorted[sorted.Length - full - 1];
        return sum / tailMass;
    }

    /// <summary>RFC-4180 CSV field escaping.</summary>
    public static string CsvEscape(string field)
    {
        if (field.IndexOfAny([',', '"', '\n', '\r']) < 0) return field;
        return "\"" + field.Replace("\"", "\"\"") + "\"";
    }

    private static string? ReadString(string[] args, string flag)
    {
        for (int i = 0; i < args.Length - 1; i++)
            if (args[i] == flag && !string.IsNullOrWhiteSpace(args[i + 1]))
                return args[i + 1];
        return null;
    }

    internal static double TwoSidedSignTestP(int wins, int losses)
    {
        int n = wins + losses;
        if (n == 0) return 1.0;
        int k = Math.Min(wins, losses);
        double tail = 0;
        for (int i = 0; i <= k; i++)
            tail += BinomialCoeff(n, i) * Math.Pow(0.5, n);
        return Math.Min(1.0, 2.0 * tail);
    }

    private static double TwoSidedWilcoxonSignedRankP(double[] diffs)
    {
        var nz = diffs.Where(d => Math.Abs(d) > 1e-9).ToArray();
        int n = nz.Length;
        if (n == 0) return 1.0;
        var ranked = nz.Select(d => (Abs: Math.Abs(d), Sign: d > 0 ? 1 : -1)).OrderBy(x => x.Abs).ToArray();
        double wPlus = 0, wMinus = 0;
        int i = 0;
        while (i < n)
        {
            int j = i + 1;
            while (j < n && Math.Abs(ranked[j].Abs - ranked[i].Abs) <= 1e-12) j++;
            double avgRank = 0.5 * (i + 1 + j);
            for (int k = i; k < j; k++)
                if (ranked[k].Sign > 0) wPlus += avgRank; else wMinus += avgRank;
            i = j;
        }
        double w = Math.Min(wPlus, wMinus);
        double mean = n * (n + 1.0) / 4.0;
        // Tie-corrected Wilcoxon variance: Var(W) = n(n+1)(2n+1)/24 - sum(t^3 - t)/48
        double tieCorr = 0.0;
        for (int ti = 0; ti < n; )
        {
            int tj = ti + 1;
            while (tj < n && Math.Abs(ranked[tj].Abs - ranked[ti].Abs) <= 1e-12) tj++;
            int tLen = tj - ti;
            if (tLen > 1) tieCorr += (double)tLen * (tLen * tLen - 1.0);
            ti = tj;
        }
        double sd = Math.Sqrt(Math.Max(0.0, n * (n + 1.0) * (2.0 * n + 1.0) / 24.0 - tieCorr / 48.0));
        if (sd <= 0) return 1.0;
        double z = Math.Max(0.0, (Math.Abs(w - mean) - 0.5) / sd);
        return Math.Min(1.0, 2.0 * NormalUpperTail(z));
    }

    private static double NormalUpperTail(double z)
    {
        // Abramowitz & Stegun 7.1.26 erfc approximation
        double x = z / Math.Sqrt(2.0);
        double t = 1.0 / (1.0 + 0.3275911 * x);
        double poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
        double erfc = poly * Math.Exp(-x * x);
        return 0.5 * erfc;
    }


    private static double TwoSidedPairedTTestP(double[] diffs)
    {
        int n = diffs.Length;
        if (n < 2) return 1.0;
        double mean = diffs.Average();
        double varSum = diffs.Sum(d => (d - mean) * (d - mean));
        if (varSum <= 1e-18) return Math.Abs(mean) <= 1e-12 ? 1.0 : 0.0;
        double se = Math.Sqrt(varSum / (n - 1.0) / n);
        double tAbs = Math.Abs(mean) / se;
        int df = n - 1;
        // Compute 2 * P(T_df >= tAbs) via substitution x = df / (df + u^2) -> I_x(df/2, 1/2)
        // High-accuracy Simpson rule on [0, tAbs] for CDF: 1 - 2 * integral_0^{tAbs} f_df(u) du
        double logC = LogGamma(0.5 * (df + 1)) - LogGamma(0.5 * df) - 0.5 * Math.Log(df * Math.PI);
        double c = Math.Exp(logC);
        int steps = 400;
        double h = tAbs / steps;
        double sum = 1.0 + Math.Pow(1.0 + (tAbs * tAbs) / df, -0.5 * (df + 1));
        for (int i = 1; i < steps; i++)
        {
            double u = i * h;
            double f = Math.Pow(1.0 + (u * u) / df, -0.5 * (df + 1));
            sum += (i % 2 == 0 ? 2.0 : 4.0) * f;
        }
        double integral = c * (h / 3.0) * sum;
        return Math.Clamp(1.0 - 2.0 * integral, 0.0, 1.0);
    }

    private static double LogGamma(double z)
    {
        // Lanczos approximation (g=7, n=9), accurate to ~1e-14
        double[] p = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
            -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
        z -= 1.0;
        double x = p[0];
        for (int i = 1; i < p.Length; i++) x += p[i] / (z + i);
        double t = z + 7.5;
        return 0.5 * Math.Log(2.0 * Math.PI) + (z + 0.5) * Math.Log(t) - t + Math.Log(x);
    }

    private static double BinomialCoeff(int n, int k)
    {
        double c = 1.0;
        for (int i = 1; i <= k; i++)
            c = c * (n - k + i) / i;
        return c;
    }
}
