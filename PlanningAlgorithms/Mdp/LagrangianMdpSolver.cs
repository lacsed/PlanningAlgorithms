using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using PlanningDES;
using UltraDES;

namespace PlanningAlgorithms.Mdp;

/// <summary>Configuration for <see cref="LagrangianMdpSolver"/>.</summary>
public sealed record LagrangianMdpConfig(
    double Gamma = ModifiedValueIterationSolver.DefaultGamma,
    int MaxSubgradientIterations = 250,
    double InitialStepSize = 1.0,
    double LocalValueTolerance = 1e-10,
    double InitialStateWeight = 0.5);

/// <summary>Solution of Lagrangian Relaxation for weakly coupled local modular SCT-MDPs.</summary>
public sealed class LagrangianMdpSolution
{
    internal LagrangianMdpSolution(
        ModularMdpDecomposition decomposition,
        double[][] bestLocalValues,
        double[][] bestMultipliers,
        double gamma,
        double uncoordinatedUpperBound,
        double optimizedUpperBound,
        double bestDualObjective,
        double initialDualObjective,
        int iterations,
        double solveMilliseconds,
        int totalLocalSweeps = 0,
        double[]? uncontrollableWeights = null)
    {
        Decomposition = decomposition;
        LocalValues = bestLocalValues;
        Multipliers = bestMultipliers;
        Gamma = gamma;
        UncoordinatedUpperBound = uncoordinatedUpperBound;
        OptimizedUpperBound = optimizedUpperBound;
        BestDualObjective = bestDualObjective;
        InitialDualObjective = initialDualObjective;
        Iterations = iterations;
        SolveMilliseconds = solveMilliseconds;
        TotalLocalSweeps = totalLocalSweeps;
        UncontrollableWeights = uncontrollableWeights;
    }

    /// <summary>Factored modular decomposition.</summary>
    public ModularMdpDecomposition Decomposition { get; }

    /// <summary>Optimized local value functions V_i*(x_i; lambda*) per module i and local state x_i.</summary>
    public double[][] LocalValues { get; }

    /// <summary>Optimized zero-sum Lagrange multipliers lambda[i][eventId] (sum_i lambda[i][e] = 0).</summary>
    public double[][] Multipliers { get; }

    /// <summary>Discount factor gamma in [0, 1).</summary>
    public double Gamma { get; }

    /// <summary>Uncoordinated dual upper bound L(0)(x_0) at lambda = 0 (or at initial multipliers when warm-started).</summary>
    public double UncoordinatedUpperBound { get; }

    /// <summary>Tightened dual upper bound L(lambda*)(x_0) &gt;= V*_mono(x_0) (exact weak duality under null weights).</summary>
    public double OptimizedUpperBound { get; }

    /// <summary>Weighted dual objective F(lambda*) = sum_i sum_s c_i(s) V_i*(s; lambda*).</summary>
    public double BestDualObjective { get; }

    /// <summary>Initial weighted dual objective F(0) (or at initial multipliers when warm-started).</summary>
    public double InitialDualObjective { get; }

    /// <summary>Number of projected subgradient iterations executed.</summary>
    public int Iterations { get; }

    /// <summary>Total Gauss-Seidel sweeps performed across all local MDPs.</summary>
    public int TotalLocalSweeps { get; }

    /// <summary>Wall-clock solve time in milliseconds.</summary>
    public double SolveMilliseconds { get; }

    /// <summary>Uncontrollable event weights used when solving, or null for the standard unweighed relaxation.</summary>
    public double[]? UncontrollableWeights { get; }

    /// <summary>Evaluates the dual upper bound L(lambda*)(x) = sum_i V_i*(x_i; lambda*) at a modular state.</summary>
    public double ValueOf(ModularState state) => Decomposition.EvaluateAdditive(state, LocalValues);

    /// <summary>Computes the 1-step greedy action ranking over the exact enabled intersection Γ(x).</summary>
    public (AbstractEvent Event, double Value)[] RankActions(ModularState state) =>
        Decomposition.RankGreedyActions(state, LocalValues, Gamma, UncontrollableWeights);
}

/// <summary>
/// Lagrangian Relaxation for weakly coupled local modular SCT-MDPs (Hawkins 2003; Adelman &amp; Mersereau 2008).
/// </summary>
/// <remarks>
/// <para>Introduces zero-sum coordination prices lambda_{i,e} across all local supervisors i = 0..m-1 for each
/// event e in Sigma_all (sum_i lambda_{i,e} = 0). Each local supervisor solves its own independent local MDP
/// M_i(lambda) over X_i where local events earn r_i(x'_i) + lambda_{i,e} and external events e not in Sigma_i
/// allow staying at x_i with reward r_i(x_i) + max_{e not in Sigma_i} lambda_{i,e}.</para>
/// <para>By weak duality, for every zero-sum lambda and every reachable global state x,
/// L(lambda)(x) = sum_i V_i*(x_i; lambda) &gt;= V*_mono(x). Minimizing the convex dual via projected subgradient
/// descent tightens the upper bound strictly toward V*_mono without ever building the monolithic state space.</para>
/// <para>When <c>uncontrollableWeights</c> is supplied, enabled local uncontrollable events are aggregated using
/// their normalized weights so online learned probabilities propagate directly into both the local value functions
/// and the greedy action ranking, with optional warm-starting of local values and multipliers.</para>
/// </remarks>
public static class LagrangianMdpSolver
{
    private const int WaitAction = -2;

    /// <summary>Solves the Lagrangian dual for a modular scheduling problem.</summary>
    public static LagrangianMdpSolution Solve(
        IModularSchedulingProblem problem,
        LagrangianMdpConfig? config = null,
        double[]? uncontrollableWeights = null,
        double[][]? initialLocalValues = null,
        double[][]? initialMultipliers = null) =>
        Solve(ModularMdpDecomposition.FromProblem(problem), config, uncontrollableWeights, initialLocalValues, initialMultipliers);

    /// <summary>Solves the Lagrangian dual for an extracted modular MDP decomposition.</summary>
    public static LagrangianMdpSolution Solve(
        ModularMdpDecomposition decomp,
        LagrangianMdpConfig? config = null,
        double[]? uncontrollableWeights = null,
        double[][]? initialLocalValues = null,
        double[][]? initialMultipliers = null)
    {
        ArgumentNullException.ThrowIfNull(decomp);
        config ??= new LagrangianMdpConfig();
        if (config.Gamma is not (>= 0 and < 1))
            throw new ArgumentOutOfRangeException(nameof(config), "Gamma must lie in [0, 1).");

        var timer = Stopwatch.StartNew();
        double gamma = config.Gamma;
        int m = decomp.Modules.Length;
        int numEvents = decomp.Events.Length;

        double[]? weightsCopy = null;
        if (uncontrollableWeights is not null)
        {
            if (uncontrollableWeights.Length != numEvents)
                throw new ArgumentException(
                    $"Expected {numEvents} event weights, got {uncontrollableWeights.Length}.",
                    nameof(uncontrollableWeights));
            weightsCopy = new double[numEvents];
            for (int e = 0; e < numEvents; e++)
            {
                double w = uncontrollableWeights[e];
                if (!decomp.IsControllable[e] && (!double.IsFinite(w) || w <= 0))
                    throw new ArgumentOutOfRangeException(nameof(uncontrollableWeights),
                        $"Weight for uncontrollable event {decomp.Events[e]} must be finite and positive.");
                weightsCopy[e] = w;
            }
        }

        // State relevance weights c_i(s): w0 on initial state s=0, (1-w0) uniform over X_i.
        double w0 = Math.Clamp(config.InitialStateWeight, 0.0, 1.0);
        var stateWeights = new double[m][];
        for (int i = 0; i < m; i++)
        {
            int ni = decomp.Modules[i].StateCount;
            stateWeights[i] = new double[ni];
            double unif = (1.0 - w0) / ni;
            for (int s = 0; s < ni; s++)
                stateWeights[i][s] = unif + (s == 0 ? w0 : 0.0);
        }

        // Precompute external events and local transitions arrays for fast inner loops.
        var externalEvents = new int[m][];
        var localEventIds = new int[m][][];
        var localEventNext = new int[m][][];
        var localCtrlIds = new int[m][][];
        var localCtrlNext = new int[m][][];
        var localUnctrlIds = new int[m][][];
        var localUnctrlNext = new int[m][][];
        for (int i = 0; i < m; i++)
        {
            var mod = decomp.Modules[i];
            externalEvents[i] = Enumerable.Range(0, numEvents).Where(e => !mod.InAlphabet[e]).ToArray();
            localEventIds[i] = new int[mod.StateCount][];
            localEventNext[i] = new int[mod.StateCount][];
            localCtrlIds[i] = new int[mod.StateCount][];
            localCtrlNext[i] = new int[mod.StateCount][];
            localUnctrlIds[i] = new int[mod.StateCount][];
            localUnctrlNext[i] = new int[mod.StateCount][];
            for (int s = 0; s < mod.StateCount; s++)
            {
                var row = mod.Transitions[s];
                var eids = new int[row.Count];
                var nxts = new int[row.Count];
                int ctrlCount = 0;
                int k = 0;
                foreach (var (eid, nxt) in row)
                {
                    eids[k] = eid;
                    nxts[k] = nxt;
                    if (decomp.IsControllable[eid]) ctrlCount++;
                    k++;
                }
                localEventIds[i][s] = eids;
                localEventNext[i][s] = nxts;

                var cIds = new int[ctrlCount];
                var cNxt = new int[ctrlCount];
                var uIds = new int[row.Count - ctrlCount];
                var uNxt = new int[row.Count - ctrlCount];
                int ci = 0, ui = 0;
                for (int j = 0; j < eids.Length; j++)
                {
                    if (decomp.IsControllable[eids[j]])
                    {
                        cIds[ci] = eids[j];
                        cNxt[ci] = nxts[j];
                        ci++;
                    }
                    else
                    {
                        uIds[ui] = eids[j];
                        uNxt[ui] = nxts[j];
                        ui++;
                    }
                }
                localCtrlIds[i][s] = cIds;
                localCtrlNext[i][s] = cNxt;
                localUnctrlIds[i][s] = uIds;
                localUnctrlNext[i][s] = uNxt;
            }
        }

        var lambda = new double[m][];
        var bestLambda = new double[m][];
        var localV = new double[m][];
        var bestV = new double[m][];
        var localPolicy = new int[m][];
        var localNext = new int[m][];
        var subgrad = new double[m][];

        for (int i = 0; i < m; i++)
        {
            lambda[i] = new double[numEvents];
            bestLambda[i] = new double[numEvents];
            localV[i] = new double[decomp.Modules[i].StateCount];
            bestV[i] = new double[decomp.Modules[i].StateCount];
            localPolicy[i] = new int[decomp.Modules[i].StateCount];
            localNext[i] = new int[decomp.Modules[i].StateCount];
            subgrad[i] = new double[numEvents];

            if (initialLocalValues is not null)
            {
                if (initialLocalValues.Length != m || initialLocalValues[i].Length != localV[i].Length)
                    throw new ArgumentException("Initial local values dimensions do not match decomposition.", nameof(initialLocalValues));
                Array.Copy(initialLocalValues[i], localV[i], localV[i].Length);
            }

            if (initialMultipliers is not null)
            {
                if (initialMultipliers.Length != m || initialMultipliers[i].Length != numEvents)
                    throw new ArgumentException("Initial multipliers dimensions do not match decomposition.", nameof(initialMultipliers));
                Array.Copy(initialMultipliers[i], lambda[i], numEvents);
            }
        }

        // Enforce exact zero-sum on initial multipliers if warm-started.
        if (initialMultipliers is not null && m > 0)
        {
            for (int e = 0; e < numEvents; e++)
            {
                double meanL = 0;
                for (int i = 0; i < m; i++) meanL += lambda[i][e];
                meanL /= m;
                for (int i = 0; i < m; i++) lambda[i][e] -= meanL;
            }
        }

        double uncoordinatedUb = 0;
        double initialDualObj = 0;
        double bestDualObj = double.PositiveInfinity;
        double bestUb = double.PositiveInfinity;

        int maxIter = m <= 1 ? 1 : Math.Max(1, config.MaxSubgradientIterations);
        int executedIter = 0;
        int totalLocalSweeps = 0;

        for (int iter = 0; iter < maxIter; iter++)
        {
            executedIter = iter + 1;
            double ubX0 = 0;
            double dualObj = 0;

            for (int i = 0; i < m; i++)
            {
                totalLocalSweeps += weightsCopy is null
                    ? SolveLocalMdp(
                        decomp.Modules[i],
                        localEventIds[i],
                        localEventNext[i],
                        externalEvents[i],
                        lambda[i],
                        gamma,
                        config.LocalValueTolerance,
                        localV[i],
                        localPolicy[i],
                        localNext[i])
                    : SolveWeightedLocalMdp(
                        decomp.Modules[i],
                        localCtrlIds[i],
                        localCtrlNext[i],
                        localUnctrlIds[i],
                        localUnctrlNext[i],
                        externalEvents[i],
                        lambda[i],
                        weightsCopy,
                        gamma,
                        config.LocalValueTolerance,
                        localV[i],
                        localPolicy[i],
                        localNext[i]);

                ubX0 += localV[i][0];
                var wi = stateWeights[i];
                for (int s = 0; s < wi.Length; s++)
                    dualObj += wi[s] * localV[i][s];
            }

            if (iter == 0)
            {
                uncoordinatedUb = ubX0;
                initialDualObj = dualObj;
            }

            // Track the best solution improving the dual objective (and never worse than initial ub at x_0).
            if (dualObj < bestDualObj && ubX0 <= uncoordinatedUb + 1e-9)
            {
                bestDualObj = dualObj;
                bestUb = ubX0;
                for (int i = 0; i < m; i++)
                {
                    Array.Copy(localV[i], bestV[i], localV[i].Length);
                    Array.Copy(lambda[i], bestLambda[i], numEvents);
                }
            }

            if (m <= 1 || iter == maxIter - 1)
                break;

            // Compute exact subgradient g[i][e] = discounted occupancy of event e under optimal local policy pi_i*.
            for (int i = 0; i < m; i++)
            {
                Array.Clear(subgrad[i]);
                ComputeOccupancySubgradient(
                    stateWeights[i],
                    localPolicy[i],
                    localNext[i],
                    weightsCopy is null ? null : localUnctrlIds[i],
                    weightsCopy is null ? null : localUnctrlNext[i],
                    weightsCopy,
                    gamma,
                    subgrad[i]);
            }

            // Project subgradient onto the zero-sum hyperplane sum_i g[i][e] = 0.
            double normSq = 0;
            for (int e = 0; e < numEvents; e++)
            {
                double mean = 0;
                for (int i = 0; i < m; i++) mean += subgrad[i][e];
                mean /= m;
                for (int i = 0; i < m; i++)
                {
                    double gp = subgrad[i][e] - mean;
                    subgrad[i][e] = gp;
                    normSq += gp * gp;
                }
            }

            double norm = Math.Sqrt(normSq);
            if (norm < 1e-10)
                break;

            double step = config.InitialStepSize / (Math.Sqrt(iter + 1.0) * norm);
            for (int e = 0; e < numEvents; e++)
            {
                double meanL = 0;
                for (int i = 0; i < m; i++)
                {
                    lambda[i][e] -= step * subgrad[i][e];
                    meanL += lambda[i][e];
                }
                meanL /= m;
                for (int i = 0; i < m; i++)
                    lambda[i][e] -= meanL;
            }
        }

        timer.Stop();
        return new LagrangianMdpSolution(
            decomp,
            bestV,
            bestLambda,
            gamma,
            uncoordinatedUb,
            bestUb,
            bestDualObj,
            initialDualObj,
            executedIter,
            timer.Elapsed.TotalMilliseconds,
            totalLocalSweeps,
            weightsCopy);
    }

    private static int SolveLocalMdp(
        LocalSupervisorMdp mod,
        int[][] eventIds,
        int[][] eventNext,
        int[] extEvents,
        double[] lambdaI,
        double gamma,
        double tol,
        double[] v,
        int[] policyEvent,
        int[] policyNext)
    {
        int n = mod.StateCount;
        var rewards = mod.Rewards;

        bool hasExt = extEvents.Length > 0;
        int bestExtEvent = -1;
        double bestExtLambda = double.NegativeInfinity;
        if (hasExt)
        {
            for (int k = 0; k < extEvents.Length; k++)
            {
                int e = extEvents[k];
                if (lambdaI[e] > bestExtLambda)
                {
                    bestExtLambda = lambdaI[e];
                    bestExtEvent = e;
                }
            }
        }

        // Gauss-Seidel Value Iteration with analytical self-loop acceleration.
        const int maxSweeps = 5000;
        double invOneMinusGamma = 1.0 / (1.0 - gamma);
        int sweeps = 0;

        for (int sweep = 0; sweep < maxSweeps; sweep++)
        {
            sweeps++;
            double maxDiff = 0;
            for (int s = 0; s < n; s++)
            {
                double best = double.NegativeInfinity;
                int bestE = -1;
                int bestNxt = s;

                var eids = eventIds[s];
                var nxts = eventNext[s];
                for (int k = 0; k < eids.Length; k++)
                {
                    int e = eids[k];
                    int nxt = nxts[k];
                    double val = rewards[nxt] + lambdaI[e] + gamma * v[nxt];
                    if (val > best)
                    {
                        best = val;
                        bestE = e;
                        bestNxt = nxt;
                    }
                }

                if (hasExt)
                {
                    double extStay = rewards[s] + bestExtLambda + gamma * v[s];
                    double extClosed = (rewards[s] + bestExtLambda) * invOneMinusGamma;
                    double extVal = Math.Max(extStay, extClosed);
                    if (extVal > best)
                    {
                        best = extVal;
                        bestE = bestExtEvent;
                        bestNxt = s;
                    }
                }

                if (double.IsNegativeInfinity(best))
                    best = 0;

                double diff = Math.Abs(best - v[s]);
                if (diff > maxDiff) maxDiff = diff;
                v[s] = best;
                policyEvent[s] = bestE;
                policyNext[s] = bestNxt;
            }

            if (maxDiff <= tol * (1.0 - gamma))
                break;
        }
        return sweeps;
    }

    private static int SolveWeightedLocalMdp(
        LocalSupervisorMdp mod,
        int[][] ctrlIds,
        int[][] ctrlNext,
        int[][] unctrlIds,
        int[][] unctrlNext,
        int[] extEvents,
        double[] lambdaI,
        double[] uncontrollableWeights,
        double gamma,
        double tol,
        double[] v,
        int[] policyEvent,
        int[] policyNext)
    {
        int n = mod.StateCount;
        var rewards = mod.Rewards;

        bool hasExt = extEvents.Length > 0;
        int bestExtEvent = -1;
        double bestExtLambda = double.NegativeInfinity;
        if (hasExt)
        {
            for (int k = 0; k < extEvents.Length; k++)
            {
                int e = extEvents[k];
                if (lambdaI[e] > bestExtLambda)
                {
                    bestExtLambda = lambdaI[e];
                    bestExtEvent = e;
                }
            }
        }

        const int maxSweeps = 5000;
        double invOneMinusGamma = 1.0 / (1.0 - gamma);
        int sweeps = 0;

        for (int sweep = 0; sweep < maxSweeps; sweep++)
        {
            sweeps++;
            double maxDiff = 0;
            for (int s = 0; s < n; s++)
            {
                double best = double.NegativeInfinity;
                int bestE = -1;
                int bestNxt = s;

                var cIds = ctrlIds[s];
                var cNxt = ctrlNext[s];
                for (int k = 0; k < cIds.Length; k++)
                {
                    int e = cIds[k];
                    int nxt = cNxt[k];
                    double val = rewards[nxt] + lambdaI[e] + gamma * v[nxt];
                    if (val > best)
                    {
                        best = val;
                        bestE = e;
                        bestNxt = nxt;
                    }
                }

                var uIds = unctrlIds[s];
                var uNxt = unctrlNext[s];
                if (uIds.Length > 0)
                {
                    double wSum = 0;
                    double wTotal = 0;
                    for (int k = 0; k < uIds.Length; k++)
                    {
                        int e = uIds[k];
                        int nxt = uNxt[k];
                        double w = uncontrollableWeights[e];
                        wSum += w * (rewards[nxt] + lambdaI[e] + gamma * v[nxt]);
                        wTotal += w;
                    }
                    if (wTotal > 0)
                    {
                        double waitVal = wSum / wTotal;
                        if (waitVal > best)
                        {
                            best = waitVal;
                            bestE = WaitAction;
                            bestNxt = s;
                        }
                    }
                }

                if (hasExt)
                {
                    double extStay = rewards[s] + bestExtLambda + gamma * v[s];
                    double extClosed = (rewards[s] + bestExtLambda) * invOneMinusGamma;
                    double extVal = Math.Max(extStay, extClosed);
                    if (extVal > best)
                    {
                        best = extVal;
                        bestE = bestExtEvent;
                        bestNxt = s;
                    }
                }

                if (double.IsNegativeInfinity(best))
                    best = 0;

                double diff = Math.Abs(best - v[s]);
                if (diff > maxDiff) maxDiff = diff;
                v[s] = best;
                policyEvent[s] = bestE;
                policyNext[s] = bestNxt;
            }

            if (maxDiff <= tol * (1.0 - gamma))
                break;
        }
        return sweeps;
    }

    private static void ComputeOccupancySubgradient(
        double[] c,
        int[] policyEvent,
        int[] policyNext,
        int[][]? unctrlIds,
        int[][]? unctrlNext,
        double[]? uncontrollableWeights,
        double gamma,
        double[] subgradI)
    {
        int n = c.Length;
        var d = new double[n];
        var nextD = new double[n];
        Array.Copy(c, d, n);

        // Solve (I - gamma P_pi^T) d = c by fixed-point iteration.
        for (int iter = 0; iter < 500; iter++)
        {
            Array.Copy(c, nextD, n);
            for (int s = 0; s < n; s++)
            {
                int pe = policyEvent[s];
                if (pe >= 0)
                {
                    nextD[policyNext[s]] += gamma * d[s];
                }
                else if (pe == WaitAction && unctrlIds is not null && unctrlNext is not null && uncontrollableWeights is not null)
                {
                    var uIds = unctrlIds[s];
                    var uNxt = unctrlNext[s];
                    double wTotal = 0;
                    for (int k = 0; k < uIds.Length; k++) wTotal += uncontrollableWeights[uIds[k]];
                    if (wTotal > 0)
                    {
                        double invW = 1.0 / wTotal;
                        for (int k = 0; k < uIds.Length; k++)
                            nextD[uNxt[k]] += gamma * d[s] * uncontrollableWeights[uIds[k]] * invW;
                    }
                }
            }
            double maxDiff = 0;
            for (int s = 0; s < n; s++)
            {
                double diff = Math.Abs(nextD[s] - d[s]);
                if (diff > maxDiff) maxDiff = diff;
                d[s] = nextD[s];
            }
            if (maxDiff < 1e-11)
                break;
        }

        for (int s = 0; s < n; s++)
        {
            int e = policyEvent[s];
            if (e >= 0)
            {
                subgradI[e] += d[s];
            }
            else if (e == WaitAction && unctrlIds is not null && uncontrollableWeights is not null)
            {
                var uIds = unctrlIds[s];
                double wTotal = 0;
                for (int k = 0; k < uIds.Length; k++) wTotal += uncontrollableWeights[uIds[k]];
                if (wTotal > 0)
                {
                    double invW = 1.0 / wTotal;
                    for (int k = 0; k < uIds.Length; k++)
                        subgradI[uIds[k]] += d[s] * uncontrollableWeights[uIds[k]] * invW;
                }
            }
        }
    }
}
