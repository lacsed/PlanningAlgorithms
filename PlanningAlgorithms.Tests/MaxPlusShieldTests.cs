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
    public void FormalUltraDesMaxPlusAdapterMatchesHeapPeriodsAndRunsWithZeroBlocking()
    {
        var fms = new FlexibleManufacturingSystem();
        var (heap, nominalBatch, batchStarts) = FmsFormalShieldFactory.BuildFmsHeap(fms);
        Assert.Equal(44, nominalBatch.Length);

        var nom0 = FmsFormalShieldFactory.BuildNominalCertificate(heap, nominalBatch, 0.0);
        var nom10 = FmsFormalShieldFactory.BuildNominalCertificate(heap, nominalBatch, 0.10);
        var q95B4 = FmsFormalShieldFactory.BuildSidakCertificate(heap, nominalBatch, 4, 0.95);

        Assert.InRange(nom0.CertifiedPeriod, 156.0, 156.01);
        Assert.InRange(nom10.CertifiedPeriod, 171.6, 171.61);
        // Sidak Q95 over 4 * 44 = 176 operations yields T_c ~= 344 s/batch
        Assert.InRange(q95B4.CertifiedPeriod, 340.0, 350.0);
        Assert.True(q95B4.HorizonOperations == 176);

        IShield adapter = FmsFormalShieldFactory.CreateAdapter(fms, heap, nominalBatch, batchStarts, nom10, 4);
        var initState = new ShieldState(fms.InitialState, new double[8], new int[8], 0, 0.0, HasActiveUncontrollableTasks: false);
        var startEv = fms._e[11];
        Assert.True(adapter.Evaluate(initState, startEv).Allowed);
        var disabledEv = fms._e[31];
        Assert.Equal(ShieldVerdict.DeniedDisabled, adapter.Evaluate(initState, disabledEv).Verdict);

        // Coupled execution on stochastic FMS (b=4) with both FIFO (weak) and Static SMDP (good)
        var model = SctMdpModel.FromSystem(new MonolithicLogicalSystem(fms));
        var dm = new TruncatedNormalDurationModel(0.35f, 0.2f, 3.0f);
        var fifoMetrics = new ShieldRunMetrics();
        var (fifoSeq, fifoMk) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(
            fms, 4,
            s => fms.Transitions[s].Keys.Where(e => e.IsControllable).OrderBy(e => e.ToString(), StringComparer.Ordinal).Select((e, i) => (e, (double)(100 - i))).ToArray(),
            dm, new Random(100),
            shield: FmsFormalShieldFactory.CreateAdapter(fms, heap, nominalBatch, batchStarts, q95B4, 4),
            shieldMetrics: fifoMetrics);
        Assert.True(fifoSeq.Completed);
        Assert.True(fifoMk > 0);
        Assert.True(fifoMetrics.TotalDecisions > 0);

        var smdpMetrics = new ShieldRunMetrics();
        var smdpRun = SemiMdpTimedSequenceGeneration.RunMonolithic(
            fms, 4, new SemiMdpConfig(Gamma: 0.7, Adaptive: false),
            dm, new Random(100), prebuiltModel: model,
            shield: FmsFormalShieldFactory.CreateAdapter(fms, heap, nominalBatch, batchStarts, nom10, 4),
            shieldMetrics: smdpMetrics);
        Assert.True(smdpRun.Sequence.Completed);
    }
#endif
}
