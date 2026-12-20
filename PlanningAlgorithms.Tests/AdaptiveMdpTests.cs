using System;
using System.Collections.Generic;
using System.Linq;
using PlanningAlgorithms.Core;
using PlanningAlgorithms.Mdp;
using PlanningDES;
using PlanningDES.Problems;
using PlanningDES.Simulation;
using UltraDES;
using Xunit;

namespace PlanningAlgorithms.Tests;

public sealed class AdaptiveMdpTests
{
    [Fact]
    public void MviSolver_NullAndUnitWeights_MatchExactUniformBaseline()
    {
        var problem = new IndustrialTransferLine();
        var model = SctMdpModel.FromSystem(new MonolithicLogicalSystem(problem));

        var baseline = ModifiedValueIterationSolver.Solve(model, 0.7, tolerance: 1e-12);
        var withNull = ModifiedValueIterationSolver.Solve(model, 0.7, tolerance: 1e-12, uncontrollableWeights: null);
        var unitWeights = Enumerable.Repeat(1.0, model.Events.Length).ToArray();
        var withUnits = ModifiedValueIterationSolver.Solve(model, 0.7, tolerance: 1e-12, uncontrollableWeights: unitWeights);

        for (int s = 0; s < model.StateCount; s++)
        {
            Assert.Equal(baseline.Values[s], withNull.Values[s], precision: 12);
            Assert.True(Math.Abs(baseline.Values[s] - withUnits.Values[s]) < 1e-12,
                $"State {s}: diff={Math.Abs(baseline.Values[s] - withUnits.Values[s])}");
        }
    }

    [Fact]
    public void MviSolver_WarmStart_ConvergesToExactSameValuesInFewerIterations()
    {
        var problem = new IndustrialTransferLine();
        var model = SctMdpModel.FromSystem(new MonolithicLogicalSystem(problem));

        var uniformWeights = Enumerable.Repeat(1.0, model.Events.Length).ToArray();
        var sol0 = ModifiedValueIterationSolver.Solve(model, 0.7, tolerance: 1e-12, uncontrollableWeights: uniformWeights);

        // Perturb one uncontrollable event weight by 15%.
        var shiftedWeights = (double[])uniformWeights.Clone();
        int uIdx = Array.FindIndex(model.Uncontrollable, u => u);
        Assert.True(uIdx >= 0);
        shiftedWeights[uIdx] = 1.15;

        var cold = ModifiedValueIterationSolver.Solve(model, 0.7, tolerance: 1e-12, uncontrollableWeights: shiftedWeights);
        var warm = ModifiedValueIterationSolver.Solve(model, 0.7, tolerance: 1e-12,
            uncontrollableWeights: shiftedWeights, initialValues: sol0.Values);

        Assert.True(warm.Iterations < cold.Iterations,
            $"Expected warm-start ({warm.Iterations}) < cold-start ({cold.Iterations})");
        for (int s = 0; s < model.StateCount; s++)
        {
            Assert.True(Math.Abs(cold.Values[s] - warm.Values[s]) < 1e-10,
                $"State {s}: cold={cold.Values[s]}, warm={warm.Values[s]}");
        }
    }

    [Fact]
    public void LagrangianSolver_NullWeightsBackwardCompatible_AndWarmStartSavesSweeps()
    {
        var problem = new IndustrialTransferLine();
        var decomp = ModularMdpDecomposition.FromProblem(problem);
        var cfg = new LagrangianMdpConfig(Gamma: 0.7, MaxSubgradientIterations: 80);

        var baseline = LagrangianMdpSolver.Solve(decomp, cfg);
        var withNull = LagrangianMdpSolver.Solve(decomp, cfg, uncontrollableWeights: null);
        Assert.Equal(baseline.OptimizedUpperBound, withNull.OptimizedUpperBound, precision: 12);

        var weights = Enumerable.Repeat(1.0, decomp.Events.Length).ToArray();
        var cold = LagrangianMdpSolver.Solve(decomp, cfg, uncontrollableWeights: weights);

        var shifted = (double[])weights.Clone();
        int uIdx = Array.FindIndex(decomp.IsControllable, c => !c);
        shifted[uIdx] = 1.2;

        var warmCfg = new LagrangianMdpConfig(Gamma: 0.7, MaxSubgradientIterations: 40, InitialStepSize: 0.5);
        var warm = LagrangianMdpSolver.Solve(decomp, warmCfg,
            uncontrollableWeights: shifted,
            initialLocalValues: cold.LocalValues,
            initialMultipliers: cold.Multipliers);

        Assert.True(warm.TotalLocalSweeps < cold.TotalLocalSweeps,
            $"Expected warm sweeps ({warm.TotalLocalSweeps}) < cold sweeps ({cold.TotalLocalSweeps})");
        Assert.True(double.IsFinite(warm.OptimizedUpperBound));
    }

    [Fact]
    public void AutoregressiveEstimator_ConvergesToTrueCompetingRisksProbabilities()
    {
        var events = new AbstractEvent[]
        {
            new Event("u0", Controllability.Uncontrollable),
            new Event("u1", Controllability.Uncontrollable),
            new Event("u2", Controllability.Uncontrollable)
        };
        double[] trueProbs = [0.70, 0.20, 0.10];
        var estimator = new AutoregressiveEventWeightEstimator(
            events,
            new AdaptiveWeightConfig(
                Mode: WeightUpdateMode.CompetingRisksRace,
                LearningRate: 0.12,
                DecayRate: 0.005));

        var rng = new Random(12345);
        int[] all = [0, 1, 2];
        for (int t = 0; t < 400; t++)
        {
            double r = rng.NextDouble();
            int winner = r < trueProbs[0] ? 0 : r < trueProbs[0] + trueProbs[1] ? 1 : 2;
            estimator.ObserveUncontrollable(winner, all);
        }

        var predicted = estimator.PredictedProbabilities(all);
        for (int i = 0; i < 3; i++)
        {
            Assert.True(Math.Abs(predicted[i] - trueProbs[i]) < 0.08,
                $"Event {i}: predicted={predicted[i]:F3}, true={trueProbs[i]:F3}");
        }
    }

    [Fact]
    public void AutoregressiveEstimator_TracksMidRunRegimeShift()
    {
        var events = new AbstractEvent[]
        {
            new Event("fast_then_slow", Controllability.Uncontrollable),
            new Event("slow_then_fast", Controllability.Uncontrollable)
        };
        var estimator = new AutoregressiveEventWeightEstimator(
            events,
            new AdaptiveWeightConfig(
                Mode: WeightUpdateMode.Hybrid,
                LearningRate: 0.25,
                DecayRate: 0.03,
                DurationAlpha: 0.35));

        int[] both = [0, 1];
        // Phase 1: event 0 is fast (duration 2), event 1 is slow (duration 10).
        for (int t = 0; t < 20; t++)
        {
            estimator.ObserveUncontrollable(0, both, observedDuration: 2.0);
            if (t % 4 == 0) estimator.ObserveUncontrollable(1, both, observedDuration: 10.0);
        }
        var pPhase1 = estimator.PredictedProbabilities(both);
        Assert.True(pPhase1[0] > 0.65, $"Phase 1 expected p0 > 0.65, got {pPhase1[0]:F3}");

        // Phase 2: regime shift! event 0 slows down (duration 12), event 1 speeds up (duration 2).
        for (int t = 0; t < 25; t++)
        {
            estimator.ObserveUncontrollable(1, both, observedDuration: 2.0);
            if (t % 4 == 0) estimator.ObserveUncontrollable(0, both, observedDuration: 12.0);
        }
        var pPhase2 = estimator.PredictedProbabilities(both);
        Assert.True(pPhase2[1] > 0.65, $"Phase 2 expected p1 > 0.65 after regime shift, got {pPhase2[1]:F3}");
    }

    [Theory]
    [InlineData(WeightUpdateMode.CompetingRisksRace)]
    [InlineData(WeightUpdateMode.DurationEwma)]
    [InlineData(WeightUpdateMode.Hybrid)]
    public void AdaptiveMonolithicAndLagrangian_ProduceValidSchedulesAcrossBenchmarks(WeightUpdateMode mode)
    {
        ISchedulingProblem[] problems =
        [
            new SmallFactory(),
            new IndustrialTransferLine(),
            new ParametricFms(3, 1, 2, buildMonolithic: true),
            new FourMachineTwoBufferSystem()
        ];

        foreach (var problem in problems)
        {
            var monoRun = AdaptiveTimedSequenceGeneration.RunMonolithic(
                problem,
                products: 2,
                new AdaptiveMdpConfig(
                    Gamma: 0.7,
                    WeightConfig: new AdaptiveWeightConfig(Mode: mode)));

            Assert.True(monoRun.Sequence.Completed, $"Monolithic {mode} failed on {problem.GetType().Name}");
            var monoValidation = SequenceValidator.Validate(problem, monoRun.Sequence.Sequence, products: 2);
            Assert.True(monoValidation.IsValid,
                $"Monolithic {mode} invalid on {problem.GetType().Name}: {string.Join("; ", monoValidation.Violations.Select(v => v.Message))}");

            if (problem is IModularSchedulingProblem modular && modular.LocalSupervisors.Count > 0)
            {
                var lagRun = AdaptiveTimedSequenceGeneration.RunModularLagrangian(
                    modular,
                    products: 2,
                    new AdaptiveMdpConfig(
                        Gamma: 0.7,
                        UseModularLagrangian: true,
                        WeightConfig: new AdaptiveWeightConfig(Mode: mode)));

                Assert.True(lagRun.Sequence.Completed, $"Lagrangian {mode} failed on {problem.GetType().Name}");
                var lagValidation = SequenceValidator.Validate(problem, lagRun.Sequence.Sequence, products: 2);
                Assert.True(lagValidation.IsValid,
                    $"Lagrangian {mode} invalid on {problem.GetType().Name}: {string.Join("; ", lagValidation.Violations.Select(v => v.Message))}");
            }
        }
    }

    [Fact]
    public void AdaptiveMdp_MultiBatchRollingAndNonStationaryOverride_WorkAndAdapt()
    {
        var problem = new IndustrialTransferLine();
        var model = SctMdpModel.FromSystem(new MonolithicLogicalSystem(problem));
        var estimator = new AutoregressiveEventWeightEstimator(
            model.Events,
            new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma));
        var cfg = new AdaptiveMdpConfig(Gamma: 0.7);

        // Batch 1 (cold start) -> Batch 2 (warm start + carried estimator)
        var batch1 = AdaptiveTimedSequenceGeneration.RunMonolithic(
            problem, 3, cfg, sharedEstimator: estimator, prebuiltModel: model);
        var batch2 = AdaptiveTimedSequenceGeneration.RunMonolithic(
            problem, 3, cfg, sharedEstimator: estimator, warmStartSolution: batch1.FinalMonolithicSolution, prebuiltModel: model);

        Assert.True(batch1.Sequence.Completed);
        Assert.True(batch2.Sequence.Completed);
        Assert.True(batch2.ColdStartIterations < batch1.ColdStartIterations,
            $"Batch 2 warm-start ({batch2.ColdStartIterations}) should be faster than Batch 1 cold-start ({batch1.ColdStartIterations})");

        // Non-stationary regime shift on event "4" (nominal 25 -> 125 after obs >= 15)
        var shifted = AdaptiveTimedSequenceGeneration.RunMonolithic(
            problem,
            6,
            new AdaptiveMdpConfig(Gamma: 0.7, WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
            dynamicDurationOverride: (ev, obs) => (obs >= 15 && ev.ToString() == "4") ? 125f : -1f,
            prebuiltModel: model);

        Assert.True(shifted.Sequence.Completed);
        Assert.True(shifted.ReplanCount >= 1);
        var ev4 = problem.Events.First(e => e.ToString() == "4");
        var ev2 = problem.Events.First(e => e.ToString() == "2");
        Assert.True(shifted.FinalWeights[ev4] < shifted.FinalWeights[ev2],
            $"Degraded event '4' weight ({shifted.FinalWeights[ev4]:F3}) should drop below '2' ({shifted.FinalWeights[ev2]:F3})");
    }

    [Fact]
    public void AdaptiveMdpPlanningAlgorithm_CliWrapper_MonolithicAndModular()
    {
        var problem = new IndustrialTransferLine();
        var monoAlgo = new AdaptiveMdpPlanningAlgorithm(new AdaptiveMdpConfig(Gamma: 0.7, UseModularLagrangian: false));
        var monoResult = monoAlgo.Solve(problem, new PlanningOptions { Products = 2 });
        Assert.True(monoResult.Makespan > 0);
        Assert.NotNull(monoAlgo.LastRun);
        Assert.Equal("Monolithic-MVI", monoResult.Metadata?["Mode"]);

        var modAlgo = new AdaptiveMdpPlanningAlgorithm(new AdaptiveMdpConfig(Gamma: 0.7, UseModularLagrangian: true));
        var modResult = modAlgo.Solve(problem, new PlanningOptions { Products = 2 });
        Assert.True(modResult.Makespan > 0);
        Assert.NotNull(modAlgo.LastRun);
        Assert.Equal("Modular-Lagrangian", modResult.Metadata?["Mode"]);
    }
}
