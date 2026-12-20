using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using PlanningDES;
using UltraDES;

namespace PlanningAlgorithms.Mdp;

/// <summary>Configuration for <see cref="LagrangianSemiMdpSolver"/>.</summary>
public sealed record LagrangianSemiMdpConfig(
    double Beta = 0.0,
    double Gamma = ModifiedValueIterationSolver.DefaultGamma,
    double ControllableDiscount = SemiMdpValueIterationSolver.DefaultControllableDiscount,
    int MaxSubgradientIterations = 250,
    double InitialStepSize = 1.0,
    double LocalValueTolerance = 1e-8,
    double InitialStateWeight = 0.5);

/// <summary>Solution of Modular Lagrangian Continuous-Time Semi-MDP Relaxation.</summary>
public sealed class LagrangianSemiMdpSolution
{
    internal LagrangianSemiMdpSolution(
        ModularMdpDecomposition decomposition,
        double[][] localValues,
        double[][] multipliers,
        double beta,
        double controllableDiscount,
        double[] uncontrollableRates,
        double uniformizationRate,
        int iterations,
        int totalLocalSweeps,
        double solveMilliseconds)
    {
        Decomposition = decomposition;
        LocalValues = localValues;
        Multipliers = multipliers;
        Beta = beta;
        ControllableDiscount = controllableDiscount;
        UncontrollableRates = uncontrollableRates;
        UniformizationRate = uniformizationRate;
        Iterations = iterations;
        TotalLocalSweeps = totalLocalSweeps;
        SolveMilliseconds = solveMilliseconds;
    }

    /// <summary>Factored modular decomposition.</summary>
    public ModularMdpDecomposition Decomposition { get; }

    /// <summary>Optimized local continuous-time SMDP value functions <c>V_i*(x_i; mu*)</c>.</summary>
    public double[][] LocalValues { get; }

    /// <summary>Optimized zero-sum coordination multipliers <c>mu[i][eventId]</c>.</summary>
    public double[][] Multipliers { get; }

    /// <summary>Continuous-time discount rate <c>beta &gt; 0</c>.</summary>
    public double Beta { get; }

    /// <summary>Instantaneous controllable action discount factor <c>gamma_c in (0, 1)</c>.</summary>
    public double ControllableDiscount { get; }

    /// <summary>Hazard rates <c>lambda_e = 1 / d_e</c> for uncontrollable events.</summary>
    public double[] UncontrollableRates { get; }

    /// <summary>Uniformization rate <c>nu = sum_{e in Sigma_u} lambda_e</c>.</summary>
    public double UniformizationRate { get; }

    /// <summary>Number of projected subgradient iterations executed.</summary>
    public int Iterations { get; }

    /// <summary>Total local Gauss-Seidel sweeps performed across all modules.</summary>
    public int TotalLocalSweeps { get; }

    /// <summary>Wall-clock solve time in milliseconds.</summary>
    public double SolveMilliseconds { get; }

    /// <summary>Evaluates the additive value function <c>V(x) = sum_i V_i*(x_i)</c> at a modular state.</summary>
    public double ValueOf(ModularState state) => Decomposition.EvaluateAdditive(state, LocalValues);

    /// <summary>
    /// Computes the exact 1-step greedy continuous-time SMDP action ranking over the enabled intersection
    /// <c>Gamma(x)</c> using the additive value approximation <c>V(x) = sum_i V_i*(x_i)</c>.
    /// </summary>
    public (AbstractEvent Event, double Value)[] RankActions(ModularState state)
    {
        var idx = Decomposition.StateIndices(state);
        var enabled = Decomposition.Problem.GetEnabledEvents(state);
        if (enabled.Count == 0) return [];

        int m = Decomposition.Modules.Length;
        var result = new List<(AbstractEvent Event, double Value)>(enabled.Count);
        var uncontrollable = new List<(AbstractEvent Event, int EventId)>();

        foreach (var ev in enabled)
        {
            if (!Decomposition.TryGetEventId(ev, out int eid)) continue;
            if (!ev.IsControllable)
            {
                uncontrollable.Add((ev, eid));
                continue;
            }

            double nextV = 0;
            for (int i = 0; i < m; i++)
            {
                var mod = Decomposition.Modules[i];
                int next = mod.InAlphabet[eid] ? mod.Transitions[idx[i]][eid] : idx[i];
                nextV += LocalValues[i][next];
            }
            result.Add((ev, ControllableDiscount * nextV));
        }

        if (uncontrollable.Count > 0)
        {
            double stateReward = 0;
            for (int i = 0; i < m; i++)
                stateReward += Decomposition.Modules[i].Rewards[idx[i]];

            double exitRate = 0;
            double rateWeightedNext = 0;
            foreach (var (_, eid) in uncontrollable)
            {
                double rate = UncontrollableRates[eid];
                exitRate += rate;
                double nextV = 0;
                for (int i = 0; i < m; i++)
                {
                    var mod = Decomposition.Modules[i];
                    int next = mod.InAlphabet[eid] ? mod.Transitions[idx[i]][eid] : idx[i];
                    nextV += LocalValues[i][next];
                }
                rateWeightedNext += rate * nextV;
            }

            double waitQ = (stateReward + rateWeightedNext) / (Beta + exitRate);
            foreach (var (ev, _) in uncontrollable)
                result.Add((ev, waitQ));
        }

        return result
            .OrderByDescending(p => p.Value)
            .ThenBy(p => p.Event.ToString(), StringComparer.Ordinal)
            .ToArray();
    }
}

/// <summary>
/// Modular Lagrangian Continuous-Time Semi-MDP solver combining uniformized continuous-time local Bellman
/// sweeps with projected subgradient coordination of zero-sum event multipliers.
/// </summary>
public static class LagrangianSemiMdpSolver
{
    private const int WaitAction = -2;

    /// <summary>Solves the modular Lagrangian continuous-time SMDP for a modular scheduling problem.</summary>
    public static LagrangianSemiMdpSolution Solve(
        IModularSchedulingProblem problem,
        double[]? uncontrollableRates = null,
        LagrangianSemiMdpConfig? config = null,
        double[][]? initialLocalValues = null,
        double[][]? initialMultipliers = null)
    {
        ArgumentNullException.ThrowIfNull(problem);
        var decomp = ModularMdpDecomposition.FromProblem(problem);
        var nominalDurations = SemiMdpValueIterationSolver.ExtractNominalDurations(problem.InitialScheduler, decomp.Events);
        var isUnctrl = decomp.IsControllable.Select(c => !c).ToArray();
        var rates = uncontrollableRates ?? SemiMdpValueIterationSolver.RatesFromDurations(nominalDurations, isUnctrl);
        config ??= new LagrangianSemiMdpConfig();
        double beta = config.Beta > 0
            ? config.Beta
            : SemiMdpValueIterationSolver.CalibrateBeta(nominalDurations, isUnctrl, config.Gamma);
        return Solve(decomp, rates, config with { Beta = beta }, initialLocalValues, initialMultipliers);
    }

    /// <summary>Solves the modular Lagrangian continuous-time SMDP for an extracted decomposition.</summary>
    public static LagrangianSemiMdpSolution Solve(
        ModularMdpDecomposition decomp,
        double[] uncontrollableRates,
        LagrangianSemiMdpConfig config,
        double[][]? initialLocalValues = null,
        double[][]? initialMultipliers = null)
    {
        ArgumentNullException.ThrowIfNull(decomp);
        ArgumentNullException.ThrowIfNull(uncontrollableRates);
        ArgumentNullException.ThrowIfNull(config);
        if (uncontrollableRates.Length != decomp.Events.Length)
            throw new ArgumentException(
                $"Expected {decomp.Events.Length} event rates, got {uncontrollableRates.Length}.",
                nameof(uncontrollableRates));
        if (!double.IsFinite(config.Beta) || config.Beta <= 0)
            throw new ArgumentOutOfRangeException(nameof(config), "Beta must be finite and strictly positive.");
        if (!double.IsFinite(config.ControllableDiscount) || config.ControllableDiscount <= 0 || config.ControllableDiscount >= 1)
            throw new ArgumentOutOfRangeException(nameof(config), "Controllable discount must lie in (0, 1).");

        var timer = Stopwatch.StartNew();
        double beta = config.Beta;
        double gammaC = config.ControllableDiscount;
        int m = decomp.Modules.Length;
        int numEvents = decomp.Events.Length;

        var ratesCopy = new double[numEvents];
        double nu = 0;
        for (int e = 0; e < numEvents; e++)
        {
            if (!decomp.IsControllable[e])
            {
                double r = uncontrollableRates[e];
                if (!double.IsFinite(r) || r <= 0)
                    throw new ArgumentOutOfRangeException(nameof(uncontrollableRates),
                        $"Hazard rate for uncontrollable event {decomp.Events[e]} must be finite and positive.");
                ratesCopy[e] = r;
                nu += r;
            }
        }
        nu = Math.Max(nu, 1e-6);
        double invScale = 1.0 / (beta + nu);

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

        var localCtrlIds = new int[m][][];
        var localCtrlNext = new int[m][][];
        var localUnctrlIds = new int[m][][];
        var localUnctrlNext = new int[m][][];
        for (int i = 0; i < m; i++)
        {
            var mod = decomp.Modules[i];
            localCtrlIds[i] = new int[mod.StateCount][];
            localCtrlNext[i] = new int[mod.StateCount][];
            localUnctrlIds[i] = new int[mod.StateCount][];
            localUnctrlNext[i] = new int[mod.StateCount][];
            for (int s = 0; s < mod.StateCount; s++)
            {
                var row = mod.Transitions[s];
                var cIds = new List<int>();
                var cNxt = new List<int>();
                var uIds = new List<int>();
                var uNxt = new List<int>();
                foreach (var (eid, nxt) in row)
                {
                    if (decomp.IsControllable[eid])
                    {
                        cIds.Add(eid);
                        cNxt.Add(nxt);
                    }
                    else
                    {
                        uIds.Add(eid);
                        uNxt.Add(nxt);
                    }
                }
                localCtrlIds[i][s] = cIds.ToArray();
                localCtrlNext[i][s] = cNxt.ToArray();
                localUnctrlIds[i][s] = uIds.ToArray();
                localUnctrlNext[i][s] = uNxt.ToArray();
            }
        }

        var mu = new double[m][];
        var bestMu = new double[m][];
        var localV = new double[m][];
        var bestV = new double[m][];
        var localPolicy = new int[m][];
        var localNext = new int[m][];
        var subgrad = new double[m][];

        for (int i = 0; i < m; i++)
        {
            int ni = decomp.Modules[i].StateCount;
            mu[i] = new double[numEvents];
            bestMu[i] = new double[numEvents];
            localV[i] = new double[ni];
            bestV[i] = new double[ni];
            localPolicy[i] = new int[ni];
            localNext[i] = new int[ni];
            subgrad[i] = new double[numEvents];

            if (initialLocalValues is not null)
            {
                if (initialLocalValues.Length != m || initialLocalValues[i].Length != ni)
                    throw new ArgumentException("Initial local values dimensions do not match decomposition.", nameof(initialLocalValues));
                Array.Copy(initialLocalValues[i], localV[i], ni);
            }

            if (initialMultipliers is not null)
            {
                if (initialMultipliers.Length != m || initialMultipliers[i].Length != numEvents)
                    throw new ArgumentException("Initial multipliers dimensions do not match decomposition.", nameof(initialMultipliers));
                Array.Copy(initialMultipliers[i], mu[i], numEvents);
            }
        }

        if (initialMultipliers is not null && m > 1)
        {
            for (int e = 0; e < numEvents; e++)
            {
                double mean = 0;
                for (int i = 0; i < m; i++) mean += mu[i][e];
                mean /= m;
                for (int i = 0; i < m; i++) mu[i][e] -= mean;
            }
        }

        double bestDualObj = double.PositiveInfinity;
        double initialUb = double.PositiveInfinity;
        int maxIter = Math.Max(1, config.MaxSubgradientIterations);
        int executedIter = 0;
        int totalLocalSweeps = 0;

        for (int iter = 0; iter < maxIter; iter++)
        {
            executedIter = iter + 1;
            double dualObj = 0;
            double ubX0 = 0;

            for (int i = 0; i < m; i++)
            {
                totalLocalSweeps += SolveLocalSemiMdp(
                    decomp.Modules[i],
                    localCtrlIds[i],
                    localCtrlNext[i],
                    localUnctrlIds[i],
                    localUnctrlNext[i],
                    mu[i],
                    ratesCopy,
                    beta,
                    gammaC,
                    invScale,
                    config.LocalValueTolerance,
                    localV[i],
                    localPolicy[i],
                    localNext[i]);

                ubX0 += localV[i][0];
                var wi = stateWeights[i];
                for (int s = 0; s < wi.Length; s++)
                    dualObj += wi[s] * localV[i][s];
            }

            if (iter == 0) initialUb = ubX0;

            if (dualObj < bestDualObj && ubX0 <= initialUb + 1e-6)
            {
                bestDualObj = dualObj;
                for (int i = 0; i < m; i++)
                {
                    Array.Copy(localV[i], bestV[i], localV[i].Length);
                    Array.Copy(mu[i], bestMu[i], numEvents);
                }
            }

            if (m <= 1 || iter == maxIter - 1)
                break;

            for (int i = 0; i < m; i++)
            {
                Array.Clear(subgrad[i]);
                ComputeSemiMdpOccupancySubgradient(
                    stateWeights[i],
                    localPolicy[i],
                    localNext[i],
                    localUnctrlIds[i],
                    localUnctrlNext[i],
                    ratesCopy,
                    beta,
                    gammaC,
                    invScale,
                    subgrad[i]);
            }

            double normSq = 0;
            for (int e = 0; e < numEvents; e++)
            {
                // Only coordinate shared events appearing in 2+ modules.
                if (decomp.EventModules[e].Length < 2)
                {
                    for (int i = 0; i < m; i++) subgrad[i][e] = 0;
                    continue;
                }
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
            if (norm < 1e-10) break;

            double step = config.InitialStepSize / (Math.Sqrt(iter + 1.0) * norm);
            for (int e = 0; e < numEvents; e++)
            {
                if (decomp.EventModules[e].Length < 2) continue;
                double meanM = 0;
                for (int i = 0; i < m; i++)
                {
                    mu[i][e] -= step * subgrad[i][e];
                    meanM += mu[i][e];
                }
                meanM /= m;
                for (int i = 0; i < m; i++)
                    mu[i][e] -= meanM;
            }
        }

        timer.Stop();
        return new LagrangianSemiMdpSolution(
            decomp,
            bestV,
            bestMu,
            beta,
            gammaC,
            ratesCopy,
            nu,
            executedIter,
            totalLocalSweeps,
            timer.Elapsed.TotalMilliseconds);
    }

    private static int SolveLocalSemiMdp(
        LocalSupervisorMdp mod,
        int[][] ctrlIds,
        int[][] ctrlNext,
        int[][] unctrlIds,
        int[][] unctrlNext,
        double[] muI,
        double[] rates,
        double beta,
        double gammaC,
        double invScale,
        double tol,
        double[] v,
        int[] policyEvent,
        int[] policyNext)
    {
        int n = mod.StateCount;
        var rewards = mod.Rewards;
        const int maxSweeps = 5000;
        int sweeps = 0;

        for (int sweep = 0; sweep < maxSweeps; sweep++)
        {
            sweeps = sweep + 1;
            double maxDiff = 0;
            for (int s = 0; s < n; s++)
            {
                double best = double.NegativeInfinity;
                int bestEv = -1;
                int bestNxt = s;

                var cIds = ctrlIds[s];
                var cNxt = ctrlNext[s];
                for (int k = 0; k < cIds.Length; k++)
                {
                    int eid = cIds[k];
                    int nxt = cNxt[k];
                    double q = muI[eid] * invScale + gammaC * v[nxt];
                    if (q > best)
                    {
                        best = q;
                        bestEv = eid;
                        bestNxt = nxt;
                    }
                }

                var uIds = unctrlIds[s];
                if (uIds.Length > 0)
                {
                    var uNxt = unctrlNext[s];
                    double exitRate = 0;
                    double num = rewards[s];
                    for (int k = 0; k < uIds.Length; k++)
                    {
                        int eid = uIds[k];
                        double r = rates[eid];
                        exitRate += r;
                        num += r * (v[uNxt[k]] + muI[eid] * invScale);
                    }
                    double qWait = num / (beta + exitRate);
                    if (qWait > best)
                    {
                        best = qWait;
                        bestEv = WaitAction;
                        bestNxt = s;
                    }
                }

                if (double.IsNegativeInfinity(best))
                    best = rewards[s] / beta;

                double diff = Math.Abs(best - v[s]);
                if (diff > maxDiff) maxDiff = diff;
                v[s] = best;
                policyEvent[s] = bestEv;
                policyNext[s] = bestNxt;
            }
            if (maxDiff <= tol) break;
        }
        return sweeps;
    }

    private static void ComputeSemiMdpOccupancySubgradient(
        double[] stateWeights,
        int[] policyEvent,
        int[] policyNext,
        int[][] unctrlIds,
        int[][] unctrlNext,
        double[] rates,
        double beta,
        double gammaC,
        double invScale,
        double[] subgrad)
    {
        int n = stateWeights.Length;
        var d = new double[n];
        var nextD = new double[n];
        Array.Copy(stateWeights, d, n);

        // Power iteration for discounted occupancy measure d = c + P_pi^T d.
        const int maxIter = 400;
        for (int iter = 0; iter < maxIter; iter++)
        {
            Array.Copy(stateWeights, nextD, n);
            for (int s = 0; s < n; s++)
            {
                double ds = d[s];
                if (ds <= 1e-15) continue;
                int ev = policyEvent[s];
                if (ev == WaitAction)
                {
                    var uIds = unctrlIds[s];
                    var uNxt = unctrlNext[s];
                    double exitRate = 0;
                    for (int k = 0; k < uIds.Length; k++) exitRate += rates[uIds[k]];
                    double invDenom = 1.0 / (beta + exitRate);
                    for (int k = 0; k < uIds.Length; k++)
                        nextD[uNxt[k]] += ds * rates[uIds[k]] * invDenom;
                }
                else if (ev >= 0)
                {
                    nextD[policyNext[s]] += ds * gammaC;
                }
            }

            double diff = 0;
            for (int s = 0; s < n; s++)
            {
                double delta = Math.Abs(nextD[s] - d[s]);
                if (delta > diff) diff = delta;
            }
            (d, nextD) = (nextD, d);
            if (diff < 1e-9) break;
        }

        for (int s = 0; s < n; s++)
        {
            double ds = d[s];
            if (ds <= 1e-15) continue;
            int ev = policyEvent[s];
            if (ev == WaitAction)
            {
                var uIds = unctrlIds[s];
                double exitRate = 0;
                for (int k = 0; k < uIds.Length; k++) exitRate += rates[uIds[k]];
                double factor = ds * invScale / (beta + exitRate);
                for (int k = 0; k < uIds.Length; k++)
                    subgrad[uIds[k]] += factor * rates[uIds[k]];
            }
            else if (ev >= 0)
            {
                subgrad[ev] += ds * invScale;
            }
        }
    }
}
