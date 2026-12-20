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

public sealed class FactoredLpMdpTests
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
    public void FactoredLp_ProvidesFormalUpperBound_AndValidSchedule(string _, ISchedulingProblem problem)
    {
        double gamma = ModifiedValueIterationSolver.DefaultGamma;
        var modular = Assert.IsAssignableFrom<IModularSchedulingProblem>(problem);

        var mono = SctMdpModel.FromSystem(new MonolithicLogicalSystem(problem));
        var monoSol = ModifiedValueIterationSolver.Solve(mono, gamma, 1e-12);

        var flp = FactoredLpSolver.Solve(modular, new FactoredLpConfig(Gamma: gamma));
        Assert.True(flp.Converged, $"Factored LP did not converge (maxViol={flp.MaxViolation}).");
        Assert.True(flp.MaxViolation <= 1e-5, $"Unexpected residual violation {flp.MaxViolation}.");

        // Formal upper bound theorem: V_w(x) >= V*_mono(x) for every reachable state x.
        var (bellmanRes, maxUnder, maxOver, initGap) = flp.Decomposition.ExactDiagnostics(problem, flp.Weights, gamma, mono, monoSol);
        Assert.True(flp.InitialUpperBound >= monoSol.Values[0] - 1e-5,
            $"Upper bound violated at x_0: V_w={flp.InitialUpperBound}, V*={monoSol.Values[0]}");
        Assert.True(maxUnder <= 1e-5, $"Upper bound violated at some reachable state: maxUnder={maxUnder}");

        // Certified L_inf bound: ||V_w - V*||_inf <= ||T V_w - V_w||_inf / (1 - gamma).
        double certified = flp.CertifiedErrorBound(bellmanRes);
        Assert.True(maxOver <= certified + 1e-5,
            $"Certified bound failed: maxOver={maxOver}, certified={certified}");
        Assert.True(initGap >= -1e-5);

        // Online TSG produces a valid, completed schedule.
        var planner = new FactoredLpMdpAlgorithm(new FactoredLpConfig(Gamma: gamma));
        var result = planner.Solve(problem, new PlanningOptions { Products = 2 });
        Assert.True(result.Validation?.IsValid ?? false);
        Assert.True(result.Makespan > 0);
    }

    [Fact]
    public void FactoredLp_SolvesFms_WithTinyVariableCount_AndValidUpperBound()
    {
        double gamma = ModifiedValueIterationSolver.DefaultGamma;
        var fms = new FlexibleManufacturingSystem();
        var flp = FactoredLpSolver.Solve(fms, new FactoredLpConfig(Gamma: gamma));

        Assert.True(flp.Converged, $"FMS Factored LP did not converge: maxViol={flp.MaxViolation}");
        Assert.True(flp.TotalVariables < 500, $"Expected compact local variables, got {flp.TotalVariables}");

        var mono = SctMdpModel.FromSystem(new MonolithicLogicalSystem(fms));
        var monoSol = ModifiedValueIterationSolver.Solve(mono, gamma, 1e-12);
        Assert.True(flp.InitialUpperBound >= monoSol.Values[0] - 1e-5);

        var planner = new FactoredLpMdpAlgorithm(new FactoredLpConfig(Gamma: gamma));
        var result = planner.Solve(fms, new PlanningOptions { Products = 2 });
        Assert.True(result.Validation?.IsValid ?? false);
    }

    [Fact]
    public void FactoredLp_EvaluatesFourMachineTwoBufferCounterexample()
    {
        double gamma = ModifiedValueIterationSolver.DefaultGamma;
        var problem = new FourMachineTwoBufferSystem();
        var flp = FactoredLpSolver.Solve(problem, new FactoredLpConfig(Gamma: gamma));
        Assert.True(flp.Converged);

        // Find the counterexample state (M1=I, M2=I, M3=I, M4=W, B1=F, B2=1).
        var target = FindCounterexampleState(problem);
        var ranked = flp.RankActions(target);
        Assert.Contains(ranked, r => r.Event.ToString() == "a2");
        Assert.Contains(ranked, r => r.Event.ToString() == "a3");
    }

    private static ModularState FindCounterexampleState(FourMachineTwoBufferSystem problem)
    {
        var seen = new HashSet<ModularState> { problem.InitialModularState };
        var queue = new Queue<ModularState>();
        queue.Enqueue(problem.InitialModularState);
        while (queue.Count > 0)
        {
            var s = queue.Dequeue();
            var enabled = problem.GetEnabledEvents(s);
            if (enabled.Any(e => e.ToString() == "a2") &&
                enabled.Any(e => e.ToString() == "a3") &&
                enabled.Any(e => e.ToString() == "b4") &&
                !enabled.Any(e => e.ToString() == "a1"))
                return s;
            foreach (var e in enabled)
                if (problem.TryTransition(s, e, out var next) && next is not null && seen.Add(next))
                    queue.Enqueue(next);
        }
        throw new InvalidOperationException("Counterexample state not found.");
    }
}
