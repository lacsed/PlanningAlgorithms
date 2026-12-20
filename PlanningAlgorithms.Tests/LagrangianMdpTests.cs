using System;
using System.Collections.Generic;
using System.Linq;
using PlanningAlgorithms.Core;
using PlanningAlgorithms.Mdp;
using PlanningDES;
using PlanningDES.Problems;
using UltraDES;
using Xunit;

namespace PlanningAlgorithms.Tests;

public sealed class LagrangianMdpTests
{
    public static IEnumerable<object[]> BenchmarkProblems()
    {
        yield return ["SmallFactory", new SmallFactory()];
        yield return ["IndustrialTransferLine", new IndustrialTransferLine()];
        yield return ["LinearClusterTool", new LinearClusterTool()];
        yield return ["EzpeletaFms", new EzpeletaFms()];
        yield return ["AgvTransferSystem(3)", new AgvTransferSystem(3, true)];
        yield return ["AgvTransferSystem(5)", new AgvTransferSystem(5, true)];
        yield return ["ParametricFms(3,1,2)", new ParametricFms(3, 1, 2, true)];
        yield return ["ReworkManufacturingCell", new ReworkManufacturingCell()];
        yield return ["4M-2B", new FourMachineTwoBufferSystem()];
    }

    [Theory]
    [MemberData(nameof(BenchmarkProblems))]
    public void Lagrangian_WeakDualityUpperBound_MonotonicTightening_AndValidSchedule(string _, ISchedulingProblem problem)
    {
        double gamma = ModifiedValueIterationSolver.DefaultGamma;
        var modular = Assert.IsAssignableFrom<IModularSchedulingProblem>(problem);

        var mono = SctMdpModel.FromSystem(new MonolithicLogicalSystem(problem));
        var monoSol = ModifiedValueIterationSolver.Solve(mono, gamma, 1e-12);

        var lag = LagrangianMdpSolver.Solve(modular, new LagrangianMdpConfig(Gamma: gamma));

        // Zero-sum multiplier conservation: sum_i lambda[i][e] = 0 for every event e.
        int m = lag.Decomposition.Modules.Length;
        for (int e = 0; e < lag.Decomposition.Events.Length; e++)
        {
            double sum = 0;
            for (int i = 0; i < m; i++) sum += lag.Multipliers[i][e];
            Assert.True(Math.Abs(sum) < 1e-9, $"Multipliers not zero-sum for event {e}: sum={sum}");
        }

        // Weak duality theorem: L(lambda*)(x) >= V*_mono(x) for every reachable state x.
        var (_, maxUnder, _, _) = lag.Decomposition.ExactDiagnostics(problem, lag.LocalValues, gamma, mono, monoSol);
        Assert.True(lag.OptimizedUpperBound >= monoSol.Values[0] - 1e-5,
            $"Weak duality violated at x_0: L(lambda*)={lag.OptimizedUpperBound}, V*={monoSol.Values[0]}");
        Assert.True(maxUnder <= 1e-5, $"Weak duality violated at some reachable state: maxUnder={maxUnder}");

        // Dual optimization tightens the bound: L(lambda*) <= L(0) and F(lambda*) <= F(0).
        Assert.True(lag.OptimizedUpperBound <= lag.UncoordinatedUpperBound + 1e-9,
            $"L(lambda*)={lag.OptimizedUpperBound} > L(0)={lag.UncoordinatedUpperBound}");
        Assert.True(lag.BestDualObjective <= lag.InitialDualObjective + 1e-9);

        // Online TSG produces a valid, completed schedule.
        var planner = new LagrangianMdpAlgorithm(new LagrangianMdpConfig(Gamma: gamma));
        var result = planner.Solve(problem, new PlanningOptions { Products = 2 });
        Assert.True(result.Validation?.IsValid ?? false);
        Assert.True(result.Makespan > 0);
    }

    [Fact]
    public void Lagrangian_SolvesFms_TightensBound_AndProducesValidSchedule()
    {
        double gamma = ModifiedValueIterationSolver.DefaultGamma;
        var fms = new FlexibleManufacturingSystem();
        var lag = LagrangianMdpSolver.Solve(fms, new LagrangianMdpConfig(Gamma: gamma));

        var mono = SctMdpModel.FromSystem(new MonolithicLogicalSystem(fms));
        var monoSol = ModifiedValueIterationSolver.Solve(mono, gamma, 1e-12);

        Assert.True(lag.OptimizedUpperBound >= monoSol.Values[0] - 1e-5);
        Assert.True(lag.OptimizedUpperBound < lag.UncoordinatedUpperBound,
            $"Expected strict tightening on FMS: L(0)={lag.UncoordinatedUpperBound}, L(lambda*)={lag.OptimizedUpperBound}");

        var planner = new LagrangianMdpAlgorithm(new LagrangianMdpConfig(Gamma: gamma));
        var result = planner.Solve(fms, new PlanningOptions { Products = 2 });
        Assert.True(result.Validation?.IsValid ?? false);
    }

    [Fact]
    public void Lagrangian_EvaluatesFourMachineTwoBufferCounterexample()
    {
        double gamma = ModifiedValueIterationSolver.DefaultGamma;
        var problem = new FourMachineTwoBufferSystem();
        var lag = LagrangianMdpSolver.Solve(problem, new LagrangianMdpConfig(Gamma: gamma));

        var target = FindCounterexampleState(problem);
        var ranked = lag.RankActions(target);
        Assert.Contains(ranked, r => r.Event.ToString() == "a2");
        Assert.Contains(ranked, r => r.Event.ToString() == "a3");
    }

    private static ModularState FindCounterexampleState(FourMachineTwoBufferSystem problem)
    {
        var target = problem.FindState("I", "I", "I", "W", "F", "1");
        var map = new Dictionary<ModularState, AbstractState> { [problem.InitialModularState] = problem.InitialState };
        var queue = new Queue<ModularState>();
        queue.Enqueue(problem.InitialModularState);
        while (queue.Count > 0)
        {
            var s = queue.Dequeue();
            var g = map[s];
            if (g.Equals(target)) return s;
            foreach (var e in problem.GetEnabledEvents(s))
                if (problem.TryTransition(s, e, out var next) && next is not null && !map.ContainsKey(next))
                {
                    map[next] = problem.Transitions[g][e];
                    queue.Enqueue(next);
                }
        }
        throw new InvalidOperationException("Counterexample state not found.");
    }
}
