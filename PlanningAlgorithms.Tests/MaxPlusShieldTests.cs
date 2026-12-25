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
        // 3x3 strongly connected matrix with maximum cycle mean = 5.0 (cycle 0->1->0: (4+6)/2 = 5)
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

        // Disabled event must be denied
        var disabledEv = fms.Events.First(e => e.IsControllable && !fms.Transitions[initState.LogicalState].ContainsKey(e));
        var denied = shield.Evaluate(initState, disabledEv);
        Assert.False(denied.Allowed);
        Assert.Equal(ShieldVerdict.DeniedDisabled, denied.Verdict);

        // Uncontrollable event must always be allowed by Evaluate (enters via Advance/Monitor)
        var unctrlEv = fms.Events.First(e => !e.IsControllable);
        Assert.True(shield.Evaluate(initState, unctrlEv).Allowed);

        // Advance and Monitor
        var firstAllowed = mask.First(item => item.Event.IsControllable && item.Decision.Allowed).Event;
        var nextState = shield.Advance(initState, firstAllowed);
        Assert.NotEqual(initState.LogicalState, nextState.LogicalState);
        var mon = shield.Monitor(nextState, unctrlEv);
        Assert.True(mon.Allowed);

        // Coupled execution on nominal FMS (b=2) with W-MVI gc=0.9999, Static SMDP, and ASMDP Dur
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

        var asmdpMetrics = new ShieldRunMetrics();
        var asmdpRun = SemiMdpTimedSequenceGeneration.RunMonolithic(
            fms, 2, new SemiMdpConfig(Gamma: 0.7, Adaptive: true, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
            durationModel: new TruncatedNormalDurationModel(0.35f, 0.2f, 3.0f),
            rng: new Random(100),
            prebuiltModel: model,
            shield: new FmsMaxPlusShield(fms, FmsMaxPlusModel.BuildQuantileCertificate(0.95)),
            shieldMetrics: asmdpMetrics);
        Assert.True(asmdpRun.Sequence.Completed);
    }
}
