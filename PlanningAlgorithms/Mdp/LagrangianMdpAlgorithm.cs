using System;
using System.Collections.Generic;
using System.Diagnostics;
using PlanningAlgorithms.Core;
using PlanningDES;

namespace PlanningAlgorithms.Mdp;

/// <summary>Planning algorithm driven by Lagrangian Relaxation for weakly coupled modular MDPs + TSG.</summary>
public sealed class LagrangianMdpAlgorithm : IPlanningAlgorithm
{
    private readonly LagrangianMdpConfig _config;

    /// <summary>Creates a Lagrangian Relaxation MDP planner.</summary>
    public LagrangianMdpAlgorithm(LagrangianMdpConfig? config = null) =>
        _config = config ?? new LagrangianMdpConfig();

    /// <inheritdoc/>
    public string Name => "Lagrangian MDP";

    /// <inheritdoc/>
    public string Description =>
        "Lagrangian Relaxation for weakly coupled local modular MDPs (Hawkins 2003; Adelman & Mersereau 2008) with dual upper bound and TSG.";

    /// <summary>Solution from the most recent <see cref="Solve"/> call.</summary>
    public LagrangianMdpSolution? LastSolution { get; private set; }

    /// <inheritdoc/>
    public PlanningResult Solve(ISchedulingProblem problem, PlanningOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(problem);
        int products = options?.Products ?? 1;
        if (products <= 0) throw new ArgumentOutOfRangeException(nameof(options), "Products must be positive.");
        if (problem is not IModularSchedulingProblem modular || modular.LocalSupervisors.Count == 0)
            throw new NotSupportedException("Lagrangian MDP requires an IModularSchedulingProblem with local supervisors.");

        var timer = Stopwatch.StartNew();
        var solution = LagrangianMdpSolver.Solve(modular, _config);
        var sequence = TimedSequenceGeneration.GenerateModular(modular, products, solution.RankActions);
        if (!sequence.Completed)
            throw new InvalidOperationException("TSG with Lagrangian MDP policy could not complete the requested batch.");
        timer.Stop();

        LastSolution = solution;
        var metadata = new Dictionary<string, object>
        {
            ["TotalVariables"] = solution.Decomposition.TotalLocalStates,
            ["UncoordinatedUpperBound"] = solution.UncoordinatedUpperBound,
            ["OptimizedUpperBound"] = solution.OptimizedUpperBound,
            ["InitialDualObjective"] = solution.InitialDualObjective,
            ["BestDualObjective"] = solution.BestDualObjective,
            ["SubgradientIterations"] = solution.Iterations,
            ["SolveMilliseconds"] = solution.SolveMilliseconds,
            ["Gamma"] = solution.Gamma
        };
        return PlanningHelper.BuildResult(Name, problem, sequence.Sequence, timer.Elapsed.TotalMilliseconds,
            solution.Decomposition.TotalLocalStates, options, metadata);
    }
}
