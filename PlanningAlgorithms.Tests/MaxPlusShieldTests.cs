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
        Assert.True(cert0.EnvelopeOffset > 100.0); // transient startup offset ~= 113 s
        Assert.True(q95B4.HorizonOperations == 176);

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
        var sMetrics = new ShieldRunMetrics();
        var sAdapter = FmsFormalShieldFactory.CreateCoupledAdapter(fms, coupled, cert0, 4, allowRecovery: true);
        var (sSeq, sMk) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(fms, 4, rank, dm, new Random(100), shield: sAdapter, shieldMetrics: sMetrics);
        Assert.True(uSeq.Completed && sSeq.Completed);
        Assert.InRange(sMk / uMk, 0.90, 1.10);
    }
#endif
}
