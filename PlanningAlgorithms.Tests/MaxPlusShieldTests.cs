using System;
using System.Linq;
using PlanningAlgorithms.Mdp;
using PlanningAlgorithms.Shield;
using PlanningDES;
using PlanningDES.Problems;
using UltraDES;

namespace PlanningAlgorithms.Tests;

public sealed class MaxPlusShieldTests
{
    [Fact]
    public void KarpAndKleeneStarComputeExactCycleMeanAndSubEigenvector()
    {
        double eps = MaxPlusAlgebra.Epsilon;
        double[,] a =
        {
            { 2.0, 6.0, eps },
            { 4.0, 1.0, 3.0 },
            { eps, 2.0, 4.0 }
        };

        double lambda = MaxPlusAlgebra.KarpMaxCycleMean(a);
        Assert.InRange(lambda, 5.0 - 1e-9, 5.0 + 1e-9);

        Assert.False(MaxPlusAlgebra.TryComputeSubEigenvector(a, 4.5, out _));
        Assert.True(MaxPlusAlgebra.TryComputeSubEigenvector(a, 5.0, out var v));
        Assert.NotNull(v);

        var av = MaxPlusAlgebra.MultiplyVector(a, v!);
        for (int i = 0; i < 3; i++)
            Assert.True(av[i] <= v![i] + 5.0 + 1e-9);
    }

    [Fact]
    public void TruncatedNormalQuantileIsMonotoneAndWithinSupport()
    {
        double q90 = MaxPlusAlgebra.TruncatedNormalMultiplierQuantile(0.35, 0.2, 3.0, 0.90);
        double q95 = MaxPlusAlgebra.TruncatedNormalMultiplierQuantile(0.35, 0.2, 3.0, 0.95);
        double q99 = MaxPlusAlgebra.TruncatedNormalMultiplierQuantile(0.35, 0.2, 3.0, 0.99);

        Assert.True(q90 > 1.3 && q90 < q95 && q95 < q99 && q99 <= 3.0);
    }

    [Fact]
    public void FmsSupervisorsAreFormallyNonblockingAndNonconflictingInUltraDes()
    {
        var fms = new FlexibleManufacturingSystem();
        var ver = FmsMaxPlusModel.VerifySupervisors(fms);

        Assert.True(ver.MonolithicStates > 0);
        Assert.Equal(ver.MonolithicStates, ver.MonolithicTrimStates);
        Assert.True(ver.MonolithicIsNonblocking);
        Assert.True(ver.LocalSupervisorCount > 0);
        Assert.All(ver.LocalIsNonblocking, nb => Assert.True(nb));
        Assert.False(ver.LocalsAreConflicting);
    }

    [Fact]
    public void FmsCertificateSatisfiesSubEigenvectorAndGaubertSwitchedRateBound()
    {
        var cert = FmsMaxPlusModel.BuildCertificate();
        Assert.True(cert.CertifiedPeriod >= cert.MachineLowerBound);
        Assert.True(cert.CertifiedPeriod >= cert.JobLowerBound);
        Assert.True(cert.CertifiedModeCount >= 1);
        Assert.Equal(FmsSustainableRateCertificate.StateDimension, cert.SubEigenvector.Length);

        double lambdaCombined = MaxPlusAlgebra.KarpMaxCycleMean(cert.CombinedMatrix);
        Assert.True(lambdaCombined <= cert.CertifiedPeriod + 1e-6);

        var av = MaxPlusAlgebra.MultiplyVector(cert.CombinedMatrix, cert.SubEigenvector);
        for (int i = 0; i < cert.SubEigenvector.Length; i++)
            Assert.True(av[i] <= cert.SubEigenvector[i] + cert.CertifiedPeriod + 1e-6);

        var q95 = FmsMaxPlusModel.BuildQuantileCertificate(0.95);
        Assert.True(q95.Probabilistic);
        Assert.Equal(0.95, q95.ConfidenceLevel, 6);
        Assert.True(q95.CertifiedPeriod > cert.CertifiedPeriod);
    }

    [Fact]
    public void ShieldAdapterEvaluateMaskAdvanceMonitorWorkWithZeroBlockingAcrossPolicies()
    {
        var fms = new FlexibleManufacturingSystem();
        var model = SctMdpModel.FromSystem(new MonolithicLogicalSystem(fms));
        var cert = FmsMaxPlusModel.BuildCertificate();
        IShield shield = new FmsMaxPlusShield(fms, cert);

        var initState = ((FmsMaxPlusShield)shield).CreateInitialState();
        var enabled = fms.Transitions[initState.LogicalState].Keys.ToArray();
        var mask = shield.Mask(initState, enabled);
        Assert.Equal(enabled.Length, mask.Count);
        Assert.Contains(mask, item => item.Decision.Allowed);

        var disabledEv = fms.Events.First(e => e.IsControllable && !fms.Transitions[initState.LogicalState].ContainsKey(e));
        var denied = shield.Evaluate(initState, disabledEv);
        Assert.False(denied.Allowed);
        Assert.Equal(ShieldVerdict.DeniedDisabled, denied.Verdict);

        var unctrlEv = fms.Events.First(e => !e.IsControllable);
        Assert.True(shield.Evaluate(initState, unctrlEv).Allowed);

        var firstAllowed = mask.First(item => item.Event.IsControllable && item.Decision.Allowed).Event;
        var nextState = shield.Advance(initState, firstAllowed);
        Assert.NotEqual(initState.LogicalState, nextState.LogicalState);
        var mon = shield.Monitor(nextState, unctrlEv);
        Assert.True(mon.Allowed);

        var nomDurs = SemiMdpValueIterationSolver.ExtractNominalDurations(fms, model.Events);
        var nomRates = SemiMdpValueIterationSolver.RatesFromDurations(nomDurs, model.Events.Select(e => !e.IsControllable).ToArray());
        var wmviSol = ModifiedValueIterationSolver.Solve(model, 0.7, tolerance: 1e-10,
            uncontrollableWeights: nomRates, controllableDiscount: 0.9999);

        var wmviMetrics = new ShieldRunMetrics();
        var (wmviSeq, wmviMk) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(
            fms, 2,
            s => model.TryGetIndex(s, out int idx) ? wmviSol.RankedActions(idx).Select(r => (model.Events[r.EventId], r.Value)).ToArray() : [],
            shield: new FmsMaxPlusShield(fms, cert),
            shieldMetrics: wmviMetrics);
        Assert.True(wmviSeq.Completed);
        Assert.True(wmviMk > 0);
        Assert.True(wmviMetrics.TotalDecisions > 0);

        var smdpMetrics = new ShieldRunMetrics();
        var smdpRun = SemiMdpTimedSequenceGeneration.RunMonolithic(
            fms, 2, new SemiMdpConfig(Gamma: 0.7, Adaptive: false),
            prebuiltModel: model,
            shield: new FmsMaxPlusShield(fms, cert),
            shieldMetrics: smdpMetrics);
        Assert.True(smdpRun.Sequence.Completed);
    }

#if HAS_ULTRADES_MAXPLUS
    [Fact]
    public void Coupled16SlotFormalAdapterMatchesT157AndReproducesNominal429_743_1685WithZeroInterventions()
    {
        var fms = new FlexibleManufacturingSystem();
        var model = SctMdpModel.FromSystem(new MonolithicLogicalSystem(fms));
        var coupled = FmsFormalShieldFactory.BuildCoupledFmsReference(fms, model);

        Assert.Equal(16, coupled.CoupledModel.Slots.Count);
        Assert.Equal(44, coupled.SteadyStateCycle.Length);
        Assert.Equal(157.0, coupled.NominalKarpPeriod, 6);

        var cert0 = FmsFormalShieldFactory.BuildCoupledNominalCertificate(coupled, 0.0);
        var cert10 = FmsFormalShieldFactory.BuildCoupledNominalCertificate(coupled, 0.10);
        var q95B4 = FmsFormalShieldFactory.BuildCoupledSidakCertificate(coupled, 4, 0.95);

        Assert.Equal(157.0, cert0.CertifiedPeriod, 6);
        Assert.Equal(172.7, cert10.CertifiedPeriod, 6);
        Assert.True(cert0.EnvelopeOffset > 50.0); // 44-event aligned transient startup offset
        Assert.True(q95B4.HorizonOperations == 68);

        // Nominal b=2, 4, 10 must reproduce 429, 743, 1685 with 0% interventions and 0 violations
        var nomDurs = SemiMdpValueIterationSolver.ExtractNominalDurations(fms, model.Events);
        var isUnctrl = model.Events.Select(e => !e.IsControllable).ToArray();
        var nomRates = SemiMdpValueIterationSolver.RatesFromDurations(nomDurs, isUnctrl);
        double beta = SemiMdpValueIterationSolver.CalibrateBeta(nomDurs, isUnctrl, 0.7);
        var smdpSol = SemiMdpValueIterationSolver.Solve(model, nomRates, beta, tolerance: 1e-10);
        Func<AbstractState, System.Collections.Generic.IReadOnlyList<(AbstractEvent Event, double Value)>> rank =
            s => model.TryGetIndex(s, out int idx) ? smdpSol.RankedActions(idx).Select(r => (model.Events[r.EventId], r.Value)).ToArray() : [];

        foreach (var (batches, expectedMk) in new[] { (2, 429.0), (4, 743.0), (10, 1685.0) })
        {
            var metrics = new ShieldRunMetrics();
            var adapter = FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, cert0, batches, allowRecovery: true);
            var (seq, mk) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, batches, rank, shield: adapter, shieldMetrics: metrics);
            Assert.True(seq.Completed);
            Assert.Equal(expectedMk, mk, 6);
            Assert.Equal(0, metrics.Interventions);
            Assert.Equal(0, metrics.EnvelopeViolations);
        }

        // Stochastic b=4 with AllowExcessNonIncreasingRecovery prevents serialization collapse
        var dm = new TruncatedNormalDurationModel(0.35f, 0.2f, 3.0f);
        var (uSeq, uMk) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, 4, rank, dm, new Random(100));
        // Under StrictAbort (zero bypass): never executes a denied action
        var strictMetrics = new ShieldRunMetrics();
        var (strictSeq, _) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(
            fms, 4, rank, dm, new Random(100),
            shield: FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, cert0, 4, allowRecovery: true),
            shieldMetrics: strictMetrics,
            emptyMaskPolicy: ShieldEmptyMaskPolicy.StrictAbort);
        Assert.Equal(0, strictMetrics.ForcedBypasses);
        Assert.True(strictSeq.Completed || strictMetrics.StrictShieldAborts == 1);

        // Under explicit FailOpenWithOverride: completes and logs every override as a shield violation
        var sMetrics = new ShieldRunMetrics();
        var sAdapter = FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, cert0, 4, allowRecovery: true);
        var (sSeq, sMk) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(
            fms, 4, rank, dm, new Random(100), shield: sAdapter, shieldMetrics: sMetrics,
            emptyMaskPolicy: ShieldEmptyMaskPolicy.FailOpenWithOverride);
        Assert.True(uSeq.Completed && sSeq.Completed);
        Assert.Equal(sMetrics.ForcedBypasses, sMetrics.ShieldOverrideViolations);
        Assert.InRange(sMk / uMk, 0.90, 1.10);
    }

    [Fact]
    public void NominalB2Eps5StrictAbortIsIncompleteAndCertifiedContinuationRestores429With88Events()
    {
        var fms = new FlexibleManufacturingSystem();
        var model = SctMdpModel.FromSystem(new MonolithicLogicalSystem(fms));
        var coupled = FmsFormalShieldFactory.BuildCoupledFmsReference(fms, model);
        var cert5 = FmsFormalShieldFactory.BuildCoupledNominalCertificate(coupled, 0.05);
        var nomDurs = SemiMdpValueIterationSolver.ExtractNominalDurations(fms, model.Events);
        var isUnctrl = model.Events.Select(e => !e.IsControllable).ToArray();
        var nomRates = SemiMdpValueIterationSolver.RatesFromDurations(nomDurs, isUnctrl);
        double beta = SemiMdpValueIterationSolver.CalibrateBeta(nomDurs, isUnctrl, 0.7);
        var smdpSol = SemiMdpValueIterationSolver.Solve(model, nomRates, beta, tolerance: 1e-10);
        Func<AbstractState, System.Collections.Generic.IReadOnlyList<(AbstractEvent Event, double Value)>> rank =
            st => model.TryGetIndex(st, out int idx) ? smdpSol.RankedActions(idx).Select(r => (model.Events[r.EventId], r.Value)).ToArray() : [];

        var strict = new ShieldRunMetrics();
        var (strictSeq, strictMk) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(
            fms, 2, rank,
            shield: FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, cert5, 2),
            shieldMetrics: strict,
            emptyMaskPolicy: ShieldEmptyMaskPolicy.StrictAbort);
        Assert.False(strictSeq.Completed);
        Assert.Equal(1, strict.StrictShieldAborts);
        Assert.Equal(86, strictSeq.Sequence.Length);
        Assert.Equal(389.0, strictMk, 6);

        var cont = new ShieldRunMetrics();
        var (contSeq, contMk) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(
            fms, 2, rank,
            shield: FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, cert5, 2, certifiedContinuation: true),
            shieldMetrics: cont,
            emptyMaskPolicy: ShieldEmptyMaskPolicy.CertifiedContinuation);
        Assert.True(contSeq.Completed);
        Assert.Equal(88, contSeq.Sequence.Length);
        Assert.Equal(429.0, contMk, 6);
        Assert.Equal(0, cont.StrictShieldAborts);
        Assert.Equal(0, cont.ForcedBypasses);
        Assert.Equal(1, cont.CertifiedContinuations);
    }

    [Fact]
    public void CertifiedContinuationCompletesWithoutBypassAndCountsOutsideEnvelopeDecisions()
    {
        var fms = new FlexibleManufacturingSystem();
        var model = SctMdpModel.FromSystem(new MonolithicLogicalSystem(fms));
        var coupled = FmsFormalShieldFactory.BuildCoupledFmsReference(fms, model);
        var cert5 = FmsFormalShieldFactory.BuildCoupledNominalCertificate(coupled, 0.05);

        var off = FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, cert5, 10);
        Assert.False(off.CertifiedContinuationEnabled);
        var on = FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, cert5, 10, certifiedContinuation: true);
        Assert.True(on.CertifiedContinuationEnabled);

        var nomDurs = SemiMdpValueIterationSolver.ExtractNominalDurations(fms, model.Events);
        var isUnctrl = model.Events.Select(e => !e.IsControllable).ToArray();
        var nomRates = SemiMdpValueIterationSolver.RatesFromDurations(nomDurs, isUnctrl);
        double beta = SemiMdpValueIterationSolver.CalibrateBeta(nomDurs, isUnctrl, 0.7);
        var smdpSol = SemiMdpValueIterationSolver.Solve(model, nomRates, beta, tolerance: 1e-10);
        Func<AbstractState, System.Collections.Generic.IReadOnlyList<(AbstractEvent Event, double Value)>> smdp =
            st => model.TryGetIndex(st, out int idx) ? smdpSol.RankedActions(idx).Select(r => (model.Events[r.EventId], r.Value)).ToArray() : [];
        Func<AbstractState, System.Collections.Generic.IReadOnlyList<(AbstractEvent Event, double Value)>> worst =
            st =>
            {
                if (!model.TryGetIndex(st, out int idx)) return [];
                return smdpSol.RankedActions(idx)
                    .Where(r => model.Events[r.EventId].IsControllable)
                    .OrderBy(r => r.Value)
                    .Select(r => (model.Events[r.EventId], r.Value))
                    .ToArray();
            };

        var dm = new TruncatedNormalDurationModel(0.35f, 0.2f, 3.0f);
        int strictAborts = 0;
        int continuationAborts = 0;
        int continuations = 0;
        int bypasses = 0;
        foreach (var rank in new[] { smdp, worst })
        {
            for (int seed = 300; seed < 312; seed++)
            {
                var strict = new ShieldRunMetrics();
                AdaptiveTimedSequenceGeneration.RunStaticMonolithic(
                    fms, 10, rank, dm, new Random(seed),
                    shield: FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, cert5, 10),
                    shieldMetrics: strict,
                    emptyMaskPolicy: ShieldEmptyMaskPolicy.StrictAbort);
                strictAborts += strict.StrictShieldAborts;

                var cont = new ShieldRunMetrics();
                var (seq, _) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(
                    fms, 10, rank, dm, new Random(seed),
                    shield: FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, cert5, 10, certifiedContinuation: true),
                    shieldMetrics: cont,
                    emptyMaskPolicy: ShieldEmptyMaskPolicy.CertifiedContinuation);
                continuationAborts += cont.StrictShieldAborts;
                continuations += cont.CertifiedContinuations;
                bypasses += cont.ForcedBypasses + cont.ShieldOverrideViolations;
                Assert.True(seq.Completed || cont.StrictShieldAborts > 0);
                Assert.Equal(0, cont.ForcedBypasses);
            }
        }
        Assert.Equal(0, bypasses);
        Assert.Equal(0, continuationAborts);
        Assert.True(continuations > 0 || strictAborts == 0);
    }
#endif

    [Fact]
    public void ExactEmpiricalExpectedShortfallAndCsvEscapeAreAccurate()
    {
        // For n=30, alpha=0.95 => tailMass=1.5 => (1.0 * 30 + 0.5 * 29) / 1.5 = 29.6666667
        var arr30 = Enumerable.Range(1, 30).Select(x => (double)x).ToArray();
        Assert.Equal((30.0 + 0.5 * 29.0) / 1.5, MaxPlusShieldBenchmark.ComputeEmpiricalES(arr30, 0.95), 8);

        // For n=500, alpha=0.95 => tailMass=25 exactly (no IEEE-754 ceil(25.00000000000002)=26 bug!)
        var arr500 = Enumerable.Range(1, 500).Select(x => (double)x).ToArray();
        double expected25 = Enumerable.Range(476, 25).Average();
        Assert.Equal(expected25, MaxPlusShieldBenchmark.ComputeEmpiricalES(arr500, 0.95), 8);

        // RFC-4180 CSV escaping
        Assert.Equal("plain", MaxPlusShieldBenchmark.CsvEscape("plain"));
        Assert.Equal("\"a, b\"", MaxPlusShieldBenchmark.CsvEscape("a, b"));
        Assert.Equal("\"a\"\"b\"", MaxPlusShieldBenchmark.CsvEscape("a\"b"));
    }

#if HAS_ULTRADES_MAXPLUS
    [Fact]
    public void PassiveMonitorPreservesUnshieldedTrajectoryAndTracksZeroForcedBypasses()
    {
        var fms = new FlexibleManufacturingSystem();
        var model = SctMdpModel.FromSystem(new MonolithicLogicalSystem(fms));
        var coupled = FmsFormalShieldFactory.BuildCoupledFmsReference(fms, model);
        var cert5 = FmsFormalShieldFactory.BuildCoupledNominalCertificate(coupled, 0.05);

        // Verify 44-event batch alignment on calibration trajectory
        Assert.Equal(4 * 44, coupled.NominalTrajectory.Count);
        Assert.Equal((1, 0), (coupled.NominalTrajectory[43].CompletedBatches, coupled.NominalTrajectory[43].PrefixLength));
        Assert.Equal((4, 0), (coupled.NominalTrajectory[^1].CompletedBatches, coupled.NominalTrajectory[^1].PrefixLength));

        var table = fms.Transitions;
        IReadOnlyList<(AbstractEvent, double)> Fifo(AbstractState s) =>
            table[s].Keys.Where(e => e.IsControllable)
                .OrderBy(e => int.TryParse(e.ToString(), out int n) ? n : int.MaxValue)
                .Select((e, i) => (e, (double)(1000 - i))).ToArray();

        var dm = new TruncatedNormalDurationModel(0.35f, 0.2f, 3.0f);
        var (_, uMk) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, 4, Fifo, dm, new Random(101));
        var pMet = new ShieldRunMetrics();
        var (_, pMk) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(
            fms, 4, Fifo, dm, new Random(101),
            shield: FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, cert5, 4),
            shieldMetrics: pMet, passiveMonitorOnly: true);

        Assert.Equal(uMk, pMk, 6);
        Assert.Equal(0, pMet.Interventions);
        Assert.Equal(0, pMet.ForcedBypasses);
        Assert.True(pMet.Checkpoints > 0);
    }
#endif
}
