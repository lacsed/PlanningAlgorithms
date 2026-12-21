using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using PlanningAlgorithms.Core;
using PlanningAlgorithms.Mdp;
using PlanningDES;
using PlanningDES.Problems;
using UltraDES;

namespace PlanningAlgorithms.Tests;

public sealed class SemiMdpTests
{
    [Fact]
    public void BellmanFixedPointResidualIsBelowToleranceOnBenchmarks()
    {
        ISchedulingProblem[] problems =
        [
            new SmallFactory(),
            new IndustrialTransferLine(),
            new FlexibleManufacturingSystem()
        ];

        foreach (var problem in problems)
        {
            var model = SctMdpModel.FromSystem(new MonolithicLogicalSystem(problem));
            var nominalDurations = SemiMdpValueIterationSolver.ExtractNominalDurations(problem, model.Events);
            var rates = SemiMdpValueIterationSolver.RatesFromDurations(nominalDurations, model.Uncontrollable);
            double beta = SemiMdpValueIterationSolver.CalibrateBeta(nominalDurations, model.Uncontrollable, 0.7);

            var sol = SemiMdpValueIterationSolver.Solve(model, rates, beta, tolerance: 1e-10);
            Assert.True(sol.Residual <= 1e-10, $"Expected residual <= 1e-10, got {sol.Residual}");
            Assert.True(sol.Iterations > 0);

            // Independently verify exact Bellman fixed point at every state.
            double maxErr = 0;
            for (int x = 0; x < model.StateCount; x++)
            {
                double best = double.NegativeInfinity;
                var cNext = model.ControllableNext[x];
                for (int i = 0; i < cNext.Length; i++)
                    best = Math.Max(best, sol.ControllableDiscount * sol.Values[cNext[i]]);

                var uNext = model.UncontrollableNext[x];
                if (uNext.Length > 0)
                {
                    var uEv = model.UncontrollableEvents[x];
                    double exitRate = 0;
                    double num = model.Rewards[x];
                    for (int i = 0; i < uNext.Length; i++)
                    {
                        double r = rates[uEv[i]];
                        exitRate += r;
                        num += r * sol.Values[uNext[i]];
                    }
                    best = Math.Max(best, num / (beta + exitRate));
                }

                if (double.IsNegativeInfinity(best)) best = model.Rewards[x] / beta;
                maxErr = Math.Max(maxErr, Math.Abs(best - sol.Values[x]));
            }

            Assert.True(maxErr <= 1e-9, $"Independent Bellman check failed on {problem.GetType().Name}: maxErr={maxErr}");
        }
    }

    [Fact]
    public void ScaleFreeBetaCalibrationMatchesDiscreteDiscountIdenticallyUnderUniformDurations()
    {
        // Construct a 2-state cycle: s0 --(c1, ctrl)--> s1 --(u1, unctrl, d=10)--> s0 with r(s0)=0, r(s1)=1.
        var c1 = new Event("c1", Controllability.Controllable);
        var u1 = new Event("u1", Controllability.Uncontrollable);
        var system = new SyntheticLogicalSystem(
            events: [c1, u1],
            initial: "s0",
            states:
            [
                ("s0", 0.0, [(c1, "s1")]),
                ("s1", 1.0, [(u1, "s0")])
            ]);

        var model = SctMdpModel.FromSystem(system);
        double dBar = 10.0;
        double gamma = 0.7;
        var durations = model.Uncontrollable.Select(u => u ? dBar : 0.0).ToArray();
        var rates = SemiMdpValueIterationSolver.RatesFromDurations(durations, model.Uncontrollable);
        double beta = SemiMdpValueIterationSolver.CalibrateBeta(durations, model.Uncontrollable, gamma);

        // Verify Lambda(s1) / (beta + Lambda(s1)) == gamma identically.
        int s1 = model.TryGetIndex("s1", out int idx1) ? idx1 : throw new InvalidOperationException();
        var sol = SemiMdpValueIterationSolver.Solve(model, rates, beta, controllableDiscount: 0.999999, tolerance: 1e-12);
        double effectiveDiscount = sol.ExitRates[s1] / (beta + sol.ExitRates[s1]);
        Assert.Equal(gamma, effectiveDiscount, precision: 12);

        // Analytical closed form for V(s1): V(s1) = (1 + lambda * gamma_c * V(s1)) / (beta + lambda)
        // => V(s1) = (1 / (beta + lambda)) / (1 - gamma_c * gamma) = (gamma * dBar) / (1 - gamma_c * gamma).
        double expectedVs1 = (gamma * dBar) / (1.0 - sol.ControllableDiscount * gamma);
        Assert.Equal(expectedVs1, sol.Values[s1], precision: 9);
    }

    [Fact]
    public void StrictlyContractsEvenWithZeroTimeControllableCycle()
    {
        var c1 = new Event("c1", Controllability.Controllable);
        var c2 = new Event("c2", Controllability.Controllable);
        var u1 = new Event("u1", Controllability.Uncontrollable);
        var system = new SyntheticLogicalSystem(
            events: [c1, c2, u1],
            initial: "s0",
            states:
            [
                ("s0", 0.0, [(c1, "s1")]),
                ("s1", 0.0, [(c2, "s0"), (c1, "s2")]), // controllable cycle s0 <-> s1
                ("s2", 2.0, [(u1, "s0")])
            ]);

        var model = SctMdpModel.FromSystem(system);
        var rates = model.Uncontrollable.Select(u => u ? 0.25 : 0.0).ToArray();
        var sol = SemiMdpValueIterationSolver.Solve(model, rates, beta: 0.1, controllableDiscount: 0.999, tolerance: 1e-10);

        Assert.True(sol.Residual <= 1e-10);
        Assert.True(sol.Values.All(double.IsFinite));
        Assert.True(sol.Values.All(v => v > 0));
    }

    [Fact]
    public void WarmStartConvergesToSameFixedPointWithFewerIterations()
    {
        var problem = new FlexibleManufacturingSystem();
        var model = SctMdpModel.FromSystem(new MonolithicLogicalSystem(problem));
        var nominalDurations = SemiMdpValueIterationSolver.ExtractNominalDurations(problem, model.Events);
        var nominalRates = SemiMdpValueIterationSolver.RatesFromDurations(nominalDurations, model.Uncontrollable);
        double beta = SemiMdpValueIterationSolver.CalibrateBeta(nominalDurations, model.Uncontrollable, 0.7);

        var baseSol = SemiMdpValueIterationSolver.Solve(model, nominalRates, beta, tolerance: 1e-8);

        // Perturb one uncontrollable rate slightly (simulating an online EWMA update).
        var perturbedRates = (double[])nominalRates.Clone();
        int uIdx = Array.FindIndex(model.Uncontrollable, u => u);
        perturbedRates[uIdx] *= 0.85;

        var cold = SemiMdpValueIterationSolver.Solve(model, perturbedRates, beta, tolerance: 1e-8);
        var warm = SemiMdpValueIterationSolver.Solve(model, perturbedRates, beta, tolerance: 1e-8, initialValues: baseSol.Values);

        Assert.True(warm.Iterations < cold.Iterations,
            $"Expected warm-start iterations ({warm.Iterations}) < cold-start iterations ({cold.Iterations}).");

        double maxDiff = 0;
        for (int x = 0; x < model.StateCount; x++)
            maxDiff = Math.Max(maxDiff, Math.Abs(cold.Values[x] - warm.Values[x]));
        Assert.True(maxDiff < 1e-6, $"Warm-start fixed point differed by {maxDiff}");
    }

    [Fact]
    public void OnlineAdaptiveSmdpTracksRegimeShiftRateChange()
    {
        var itl = new IndustrialTransferLine();
        var model = SctMdpModel.FromSystem(new MonolithicLogicalSystem(itl));

        var afterShift = SemiMdpTimedSequenceGeneration.RunMonolithic(
            itl,
            products: 15,
            new SemiMdpConfig(
                Gamma: 0.7,
                Adaptive: true,
                WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
            dynamicDurationOverride: (ev, obs) => (obs >= 30 && ev.ToString() == "4") ? 125f : -1f,
            prebuiltModel: model);

        Assert.True(afterShift.Sequence.Completed);
        Assert.True(afterShift.ReplanCount > 0, "Expected at least one online replan during regime shift.");

        var ev4 = itl.Events.First(e => e.ToString() == "4");
        var ev2 = itl.Events.First(e => e.ToString() == "2");
        double ratio = afterShift.FinalRates[ev2] / afterShift.FinalRates[ev4];
        Assert.True(ratio > 3.5 && ratio < 6.0, $"Expected rate ratio near 5x after 5x slowdown, got {ratio:F2}x");
    }

    [Fact]
    public void StaticAdaptiveAndModularLagrangianSmdpProduceValidSchedulesAcrossBenchmarks()
    {
        ISchedulingProblem[] problems =
        [
            new SmallFactory(),
            new IndustrialTransferLine(),
            new FlexibleManufacturingSystem(),
            new ParametricFms(3, 1, 2, true)
        ];

        foreach (var problem in problems)
        {
            var options = new PlanningOptions { Products = 2, ValidateResult = true };

            var staticPlanner = new SemiMdpPlanningAlgorithm(new SemiMdpConfig(Gamma: 0.7, Adaptive: false));
            var staticRes = staticPlanner.Solve(problem, options);
            Assert.True(staticRes.Validation?.IsValid);
            Assert.True(staticRes.Makespan > 0);

            var adaptivePlanner = new SemiMdpPlanningAlgorithm(new SemiMdpConfig(Gamma: 0.7, Adaptive: true));
            var adaptiveRes = adaptivePlanner.Solve(problem, options);
            Assert.True(adaptiveRes.Validation?.IsValid);
            Assert.True(adaptiveRes.Makespan > 0);

            if (problem is IModularSchedulingProblem)
            {
                var lagPlanner = new SemiMdpPlanningAlgorithm(new SemiMdpConfig(Gamma: 0.7, Adaptive: true, UseModularLagrangian: true));
                var lagRes = lagPlanner.Solve(problem, options);
                Assert.True(lagRes.Validation?.IsValid);
                Assert.True(lagRes.Makespan > 0);
            }
        }
    }

    [Fact]
    public void CliSupportsSmdpAndAdaptiveSmdpAlgorithms()
    {
        using var output = new StringWriter();
        using var error = new StringWriter();
        int code = BenchmarkRunner.Run(
            ["--problem", "smallfactory", "--batch", "2", "--algorithms", "smdp,asmdp", "--gamma", "0.7"],
            output,
            error);

        Assert.Equal(0, code);
        Assert.Empty(error.ToString());
        string text = output.ToString();
        Assert.Contains("SemiMDP", text);
        Assert.Contains("AdaptiveSemiMDP", text);
        Assert.Equal(2, text.Split('\n').Count(line => line.Contains("Yes")));
    }

    private sealed class SyntheticLogicalSystem(
        IReadOnlyList<AbstractEvent> events,
        object initial,
        IReadOnlyList<(object State, double Reward, IReadOnlyList<(AbstractEvent Event, object Next)> Transitions)> states)
        : ILogicalSystem
    {
        public IReadOnlyList<AbstractEvent> Events => events;
        public object InitialState => initial;
        public IEnumerable<(object State, double Reward, IReadOnlyList<(AbstractEvent Event, object Next)> Transitions)> Explore() => states;
    }

    [Fact]
    public void WarmStart_MatchesColdStartMakespan_AndReducesReplanSweepsOnFmsRegimeShift()
    {
        var fms = new FlexibleManufacturingSystem();
        var model = SctMdpModel.FromSystem(new MonolithicLogicalSystem(fms));
        Func<AbstractEvent, int, float> shift = (ev, obs) =>
            (obs >= 40 && (ev.ToString() == "42" || ev.ToString() == "52" || ev.ToString() == "54")) ? 95f : -1f;

        var cold = SemiMdpTimedSequenceGeneration.RunMonolithic(
            fms, 10,
            new SemiMdpConfig(Gamma: 0.7, Adaptive: true, UseWarmStart: false,
                WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
            dynamicDurationOverride: shift, prebuiltModel: model);

        var warm = SemiMdpTimedSequenceGeneration.RunMonolithic(
            fms, 10,
            new SemiMdpConfig(Gamma: 0.7, Adaptive: true, UseWarmStart: true,
                WeightConfig: new AdaptiveWeightConfig(Mode: WeightUpdateMode.DurationEwma)),
            dynamicDurationOverride: shift, prebuiltModel: model);

        Assert.True(cold.Sequence.Completed);
        Assert.True(warm.Sequence.Completed);
        Assert.Equal(cold.Makespan, warm.Makespan, precision: 6);
        Assert.Equal(cold.ReplanCount, warm.ReplanCount);
        Assert.True(warm.ReplanCount > 0);
        Assert.True(warm.AverageWarmStartIterations < cold.AverageWarmStartIterations);
    }

    [Fact]
    public void WeightedMvi_WithNearUnitControllableDiscount_RecoversFmsNominalMakespan()
    {
        var fms = new FlexibleManufacturingSystem();
        var model = SctMdpModel.FromSystem(new MonolithicLogicalSystem(fms));
        var nomRates = SemiMdpValueIterationSolver.RatesFromDurations(
            SemiMdpValueIterationSolver.ExtractNominalDurations(fms, model.Events),
            model.Events.Select(e => !e.IsControllable).ToArray());

        var sol = ModifiedValueIterationSolver.Solve(
            model, gamma: 0.7, tolerance: 1e-10, uncontrollableWeights: nomRates, controllableDiscount: 0.9999);
        Assert.Equal(0.9999, sol.ControllableDiscount);

        var (seq, mk) = AdaptiveTimedSequenceGeneration.RunStaticMonolithic(
            fms, 2, s => model.TryGetIndex(s, out int idx)
                ? sol.RankedActions(idx).Select(r => (model.Events[r.EventId], r.Value)).ToArray()
                : []);
        Assert.True(seq.Completed);
        Assert.Equal(429.0, mk, precision: 6);
    }
}
