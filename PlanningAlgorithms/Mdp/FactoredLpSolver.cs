using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using PlanningDES;
using UltraDES;

namespace PlanningAlgorithms.Mdp;

/// <summary>Separation strategy for the Factored Approximate Linear Program (Guestrin et al., 2003).</summary>
public enum FactoredLpSeparationMode
{
    /// <summary>Exact Variable Elimination over shared plant components (default, tightest factored bound).</summary>
    ComponentConsistentVariableElimination,

    /// <summary>Independent per-module minimization over the Cartesian product of local state spaces.</summary>
    CartesianProduct
}

/// <summary>Configuration for <see cref="FactoredLpSolver"/>.</summary>
public sealed record FactoredLpConfig(
    double Gamma = ModifiedValueIterationSolver.DefaultGamma,
    double ViolationTolerance = 1e-7,
    int MaxCuttingPlaneRounds = 500,
    int MaxSimplexPivotsPerRound = 20_000,
    FactoredLpSeparationMode SeparationMode = FactoredLpSeparationMode.ComponentConsistentVariableElimination);

/// <summary>Solution of the Factored Approximate Linear Program: additive weights w_i(x_i) with formal upper bound.</summary>
public sealed class FactoredLpSolution
{
    internal FactoredLpSolution(
        ModularMdpDecomposition decomposition,
        double[][] weights,
        double gamma,
        double initialUpperBound,
        double maxViolation,
        int totalVariables,
        int freeVariables,
        int cuttingPlaneRounds,
        int addedConstraints,
        int totalSimplexPivots,
        double solveMilliseconds,
        bool converged)
    {
        Decomposition = decomposition;
        Weights = weights;
        Gamma = gamma;
        InitialUpperBound = initialUpperBound;
        MaxViolation = maxViolation;
        TotalVariables = totalVariables;
        FreeVariables = freeVariables;
        CuttingPlaneRounds = cuttingPlaneRounds;
        AddedConstraints = addedConstraints;
        TotalSimplexPivots = totalSimplexPivots;
        SolveMilliseconds = solveMilliseconds;
        Converged = converged;
    }

    /// <summary>Factored modular decomposition used to build the ALP.</summary>
    public ModularMdpDecomposition Decomposition { get; }

    /// <summary>Additive weights w[i][x_i] per local supervisor i and local state x_i.</summary>
    public double[][] Weights { get; }

    /// <summary>Discount factor gamma in (0, 1).</summary>
    public double Gamma { get; }

    /// <summary>Formal upper bound V_w(x_0) >= V*_mono(x_0) at the initial global state.</summary>
    public double InitialUpperBound { get; }

    /// <summary>Maximum remaining constraint violation across all component-consistent states and events.</summary>
    public double MaxViolation { get; }

    /// <summary>Total local state variables D = sum_i |X_i|.</summary>
    public int TotalVariables { get; }

    /// <summary>Free LP variables D' = D - (m - 1) after gauge fixing w_i(0) = 0 for i >= 1.</summary>
    public int FreeVariables { get; }

    /// <summary>Number of cutting-plane (dual column generation) rounds executed.</summary>
    public int CuttingPlaneRounds { get; }

    /// <summary>Number of Bellman inequality constraints generated.</summary>
    public int AddedConstraints { get; }

    /// <summary>Total revised-simplex pivots across all cutting-plane rounds.</summary>
    public int TotalSimplexPivots { get; }

    /// <summary>Wall-clock solve time in milliseconds.</summary>
    public double SolveMilliseconds { get; }

    /// <summary>Whether max violation fell below the configured tolerance.</summary>
    public bool Converged { get; }

    /// <summary>Evaluates V_w(x) = sum_i w_i(x_i) at a modular state.</summary>
    public double ValueOf(ModularState state) => Decomposition.EvaluateAdditive(state, Weights);

    /// <summary>Computes the 1-step greedy action ranking over the exact enabled intersection Γ(x).</summary>
    public (AbstractEvent Event, double Value)[] RankActions(ModularState state) =>
        Decomposition.RankGreedyActions(state, Weights, Gamma);

    /// <summary>Computes the certified L_infinity error bound ||T V_w - V_w||_inf / (1 - gamma) from a Bellman residual.</summary>
    public double CertifiedErrorBound(double bellmanResidual) => bellmanResidual / (1.0 - Gamma);
}

/// <summary>
/// Factored Approximate Linear Programming solver (Guestrin, Koller, Parr &amp; Venkataraman 2003) for local modular SCT-MDPs.
/// </summary>
/// <remarks>
/// <para>Finds an additive value function V_w(x) = sum_i w_i(x_i) by solving the ALP
/// min_w sum_i sum_{x_i} c_i(x_i) w_i(x_i) subject to V_w(x) >= R(x'_e) + gamma V_w(x'_e)
/// for every component-consistent state x and every enabled event e in Γ(x).</para>
/// <para>Because per-event uncontrollable constraints dominate the uniform average over Γ(x) ∩ Σ_u,
/// every feasible w satisfies V_w >= T V_w and therefore provides a formal upper bound V_w(x) >= V*(x)
/// for all reachable states without enumerating the monolithic state space.</para>
/// </remarks>
public static class FactoredLpSolver
{
    private const int MaxVeTableSize = 100_000;

    /// <summary>Solves the Factored ALP for a modular scheduling problem.</summary>
    public static FactoredLpSolution Solve(IModularSchedulingProblem problem, FactoredLpConfig? config = null) =>
        Solve(ModularMdpDecomposition.FromProblem(problem), config);

    /// <summary>Solves the Factored ALP for an extracted modular MDP decomposition.</summary>
    public static FactoredLpSolution Solve(ModularMdpDecomposition decomp, FactoredLpConfig? config = null)
    {
        ArgumentNullException.ThrowIfNull(decomp);
        config ??= new FactoredLpConfig();
        if (config.Gamma is not (>= 0 and < 1))
            throw new ArgumentOutOfRangeException(nameof(config), "Gamma must lie in [0, 1).");

        var timer = Stopwatch.StartNew();
        double gamma = config.Gamma;
        int m = decomp.Modules.Length;

        // Build state-relevance marginals c_i(s) from a distribution alpha(x) supported on
        // genuinely reachable modular states (guaranteed component-consistent, so the ALP objective
        // sum_x alpha(x) V_w(x) is strictly bounded below by E_alpha[V*] >= 0 with zero gauge drift).
        var stateMarginals = ComputeReachableMarginals(decomp, maxSamples: 2048, initialStateWeight: 0.25);

        // Gauge fixing: w_i(0) = 0 for i >= 1 eliminates the m - 1 constant-shift degrees of freedom
        // without changing the representable additive value space {sum_i w_i(x_i)}.
        var varId = new int[m][];
        int n = 0;
        var cList = new List<double>();
        for (int i = 0; i < m; i++)
        {
            int ni = decomp.Modules[i].StateCount;
            varId[i] = new int[ni];
            for (int s = 0; s < ni; s++)
            {
                if (i > 0 && s == 0)
                {
                    varId[i][s] = -1;
                }
                else
                {
                    varId[i][s] = n++;
                    cList.Add(stateMarginals[i][s]);
                }
            }
        }

        double[] c = cList.ToArray();
        double bigM = 1000.0 * Math.Max(1.0, decomp.MaxTotalReward) / (1.0 - gamma);

        var lp = new DualColumnGenLp(n, c, bigM);
        var seenKeys = new HashSet<string>(StringComparer.Ordinal);
        int addedConstraints = 0;

        // Seed with constraints from the initial state (all events enabled at x_0).
        var initTuple = new int[m];
        for (int eid = 0; eid < decomp.Events.Length; eid++)
        {
            if (IsEventEnabled(decomp, initTuple, eid))
                TryAddConstraint(decomp, varId, initTuple, eid, gamma, lp, seenKeys, ref addedConstraints);
        }

        var weights = new double[m][];
        for (int i = 0; i < m; i++)
            weights[i] = new double[decomp.Modules[i].StateCount];

        int rounds = 0;
        int totalPivots = 0;
        double maxViolation = double.PositiveInfinity;
        bool converged = false;

        for (int round = 1; round <= config.MaxCuttingPlaneRounds; round++)
        {
            rounds = round;
            totalPivots += lp.SolveMaster(config.MaxSimplexPivotsPerRound);
            ExtractWeights(lp.PrimalW, varId, weights);

            // Factored separation across all events e in Sigma_all.
            double roundMaxViol = 0;
            int addedThisRound = 0;
            var violated = new List<(double Violation, int EventId, int[] Tuple)>();

            for (int eid = 0; eid < decomp.Events.Length; eid++)
            {
                var (found, violation, tuple) = SeparateEvent(decomp, weights, eid, gamma, config.SeparationMode);
                if (!found) continue;
                if (violation > roundMaxViol) roundMaxViol = violation;
                if (violation > config.ViolationTolerance)
                    violated.Add((violation, eid, tuple));
            }

            maxViolation = roundMaxViol;
            if (violated.Count == 0)
            {
                converged = true;
                break;
            }

            // Add most-violated constraints first (multi-cut).
            violated.Sort((a, b) => b.Violation.CompareTo(a.Violation));
            foreach (var (_, eid, tuple) in violated)
            {
                if (TryAddConstraint(decomp, varId, tuple, eid, gamma, lp, seenKeys, ref addedConstraints))
                    addedThisRound++;
            }

            if (addedThisRound == 0)
            {
                // All violated cuts were already in the pool (numerical limit reached).
                converged = maxViolation <= config.ViolationTolerance * 100.0;
                break;
            }
        }

        // Final extraction.
        ExtractWeights(lp.PrimalW, varId, weights);
        double initUb = 0;
        for (int i = 0; i < m; i++)
            initUb += weights[i][0];

        timer.Stop();
        return new FactoredLpSolution(
            decomp,
            weights,
            gamma,
            initUb,
            maxViolation,
            decomp.TotalLocalStates,
            n,
            rounds,
            addedConstraints,
            totalPivots,
            timer.Elapsed.TotalMilliseconds,
            converged);
    }


    /// <summary>
    /// Samples reachable modular states by bounded BFS + deterministic random walks from x_0
    /// and returns the exact per-module marginals c_i(s) = sum_x alpha(x) 1[x_i = s].
    /// </summary>
    private static double[][] ComputeReachableMarginals(ModularMdpDecomposition decomp, int maxSamples, double initialStateWeight)
    {
        int m = decomp.Modules.Length;
        var problem = decomp.Problem;
        var visited = new HashSet<ModularState> { problem.InitialModularState };
        var samples = new List<int[]> { decomp.StateIndices(problem.InitialModularState) };
        var queue = new Queue<ModularState>();
        queue.Enqueue(problem.InitialModularState);

        while (queue.Count > 0 && samples.Count < maxSamples)
        {
            var s = queue.Dequeue();
            foreach (var e in problem.GetEnabledEvents(s))
            {
                if (samples.Count >= maxSamples) break;
                if (problem.TryTransition(s, e, out var next) && next is not null && visited.Add(next))
                {
                    samples.Add(decomp.StateIndices(next));
                    queue.Enqueue(next);
                }
            }
        }

        // Also run a few deterministic random walks to reach deeper states in large systems (e.g. FMS).
        if (samples.Count == maxSamples)
        {
            var rng = new Random(42);
            var walkSamples = new List<int[]>();
            for (int w = 0; w < 32; w++)
            {
                var cur = problem.InitialModularState;
                for (int step = 0; step < 64; step++)
                {
                    var enabled = problem.GetEnabledEvents(cur).OrderBy(e => e.ToString(), StringComparer.Ordinal).ToArray();
                    if (enabled.Length == 0) break;
                    var ev = enabled[rng.Next(enabled.Length)];
                    if (!problem.TryTransition(cur, ev, out var nxt) || nxt is null) break;
                    cur = nxt;
                    walkSamples.Add(decomp.StateIndices(cur));
                }
            }
            samples.AddRange(walkSamples);
        }

        var marginals = new double[m][];
        for (int i = 0; i < m; i++)
            marginals[i] = new double[decomp.Modules[i].StateCount];

        // Weight initialStateWeight on x_0 and (1 - initialStateWeight) uniformly over all sampled reachable states.
        for (int i = 0; i < m; i++)
            marginals[i][0] += initialStateWeight;

        double sampleW = (1.0 - initialStateWeight) / samples.Count;
        foreach (var tup in samples)
        {
            for (int i = 0; i < m; i++)
                marginals[i][tup[i]] += sampleW;
        }

        return marginals;
    }

    private static void ExtractWeights(double[] primalW, int[][] varId, double[][] weights)
    {
        for (int i = 0; i < weights.Length; i++)
        {
            for (int s = 0; s < weights[i].Length; s++)
            {
                int vid = varId[i][s];
                weights[i][s] = vid >= 0 ? primalW[vid] : 0.0;
            }
        }
    }

    private static bool IsEventEnabled(ModularMdpDecomposition decomp, int[] tuple, int eid)
    {
        foreach (int i in decomp.EventModules[eid])
            if (!decomp.Modules[i].Transitions[tuple[i]].ContainsKey(eid))
                return false;
        return true;
    }

    private static bool TryAddConstraint(
        ModularMdpDecomposition decomp,
        int[][] varId,
        int[] tuple,
        int eid,
        double gamma,
        DualColumnGenLp lp,
        HashSet<string> seenKeys,
        ref int addedCount)
    {
        string key = eid.ToString(System.Globalization.CultureInfo.InvariantCulture) + ":" + string.Join(',', tuple);
        if (!seenKeys.Add(key)) return false;

        // Constraint: sum_i (w_i(x_i) - gamma * w_i(x'_i)) >= sum_i r_i(x'_i)
        var coeffs = new Dictionary<int, double>();
        double rhs = 0;
        for (int i = 0; i < decomp.Modules.Length; i++)
        {
            int xi = tuple[i];
            int next = decomp.Modules[i].InAlphabet[eid]
                ? decomp.Modules[i].Transitions[xi][eid]
                : xi;
            rhs += decomp.Modules[i].Rewards[next];

            int vCur = varId[i][xi];
            int vNext = varId[i][next];
            if (vCur == vNext)
            {
                if (vCur >= 0)
                    coeffs[vCur] = coeffs.GetValueOrDefault(vCur) + (1.0 - gamma);
            }
            else
            {
                if (vCur >= 0)
                    coeffs[vCur] = coeffs.GetValueOrDefault(vCur) + 1.0;
                if (vNext >= 0)
                    coeffs[vNext] = coeffs.GetValueOrDefault(vNext) - gamma;
            }
        }

        var idxList = new List<int>(coeffs.Count);
        var valList = new List<double>(coeffs.Count);
        foreach (var (k, v) in coeffs)
        {
            if (Math.Abs(v) > 1e-15)
            {
                idxList.Add(k);
                valList.Add(v);
            }
        }

        lp.AddColumn(idxList.ToArray(), valList.ToArray(), rhs);
        addedCount++;
        return true;
    }

    /// <summary>
    /// Finds the state x* maximizing violation R(x'_e) + gamma V_w(x'_e) - V_w(x) = -sum_i g_{e,i}(x_i).
    /// </summary>
    private static (bool Found, double Violation, int[] Tuple) SeparateEvent(
        ModularMdpDecomposition decomp,
        double[][] weights,
        int eid,
        double gamma,
        FactoredLpSeparationMode mode)
    {
        int m = decomp.Modules.Length;
        var margins = new double[m][];

        for (int i = 0; i < m; i++)
        {
            var mod = decomp.Modules[i];
            var g = new double[mod.StateCount];
            bool anyFinite = false;
            if (mod.InAlphabet[eid])
            {
                for (int s = 0; s < mod.StateCount; s++)
                {
                    if (mod.Transitions[s].TryGetValue(eid, out int next))
                    {
                        g[s] = weights[i][s] - gamma * weights[i][next] - mod.Rewards[next];
                        anyFinite = true;
                    }
                    else
                    {
                        g[s] = double.PositiveInfinity;
                    }
                }
            }
            else
            {
                for (int s = 0; s < mod.StateCount; s++)
                    g[s] = (1.0 - gamma) * weights[i][s] - mod.Rewards[s];
                anyFinite = mod.StateCount > 0;
            }
            if (!anyFinite)
                return (false, 0, []);
            margins[i] = g;
        }

        if (mode == FactoredLpSeparationMode.CartesianProduct || decomp.SharedComponentDomains.Length == 0)
            return SeparateCartesian(margins);

        var ve = SeparateVariableElimination(decomp, margins);
        if (ve.Overflow)
            return SeparateCartesian(margins);
        return (ve.Found, ve.Violation, ve.Tuple);
    }

    private static (bool Found, double Violation, int[] Tuple) SeparateCartesian(double[][] margins)
    {
        int m = margins.Length;
        var tuple = new int[m];
        double totalMargin = 0;
        for (int i = 0; i < m; i++)
        {
            double best = double.PositiveInfinity;
            int bestS = -1;
            var g = margins[i];
            for (int s = 0; s < g.Length; s++)
            {
                if (g[s] < best)
                {
                    best = g[s];
                    bestS = s;
                }
            }
            if (bestS < 0 || double.IsPositiveInfinity(best))
                return (false, 0, []);
            tuple[i] = bestS;
            totalMargin += best;
        }
        return (true, -totalMargin, tuple);
    }

    private sealed class VeFactor
    {
        public required int[] Scope { get; init; }
        public required int[] Strides { get; init; }
        public required double[] Values { get; init; }
        public int[]? LocalBestState { get; init; } // only for initial module factors
    }

    private sealed record ElimRecord(int Component, int[] RemainingScope, int[] RemainingStrides, int[] BestCompValue);

    private static (bool Found, double Violation, int[] Tuple, bool Overflow) SeparateVariableElimination(
        ModularMdpDecomposition decomp,
        double[][] margins)
    {
        int m = decomp.Modules.Length;
        int numShared = decomp.SharedComponentDomains.Length;
        int[] domains = decomp.SharedComponentDomains;

        var tuple = new int[m];
        double constantMargin = 0;
        var moduleFactors = new VeFactor?[m];
        var activeFactors = new List<VeFactor>();

        for (int i = 0; i < m; i++)
        {
            var mod = decomp.Modules[i];
            var g = margins[i];
            if (mod.SharedComponents.Length == 0)
            {
                double best = double.PositiveInfinity;
                int bestS = -1;
                for (int s = 0; s < g.Length; s++)
                    if (g[s] < best) { best = g[s]; bestS = s; }
                if (bestS < 0 || double.IsPositiveInfinity(best))
                    return (false, 0, [], false);
                tuple[i] = bestS;
                constantMargin += best;
                continue;
            }

            var scope = mod.SharedComponents;
            var (strides, tableSize) = ComputeStrides(scope, domains);
            if (tableSize > MaxVeTableSize)
                return (false, 0, [], true);

            var vals = new double[tableSize];
            var bestLocal = new int[tableSize];
            Array.Fill(vals, double.PositiveInfinity);
            Array.Fill(bestLocal, -1);

            for (int s = 0; s < mod.StateCount; s++)
            {
                if (double.IsPositiveInfinity(g[s])) continue;
                int idx = 0;
                var sv = mod.SharedComponentValues[s];
                for (int k = 0; k < scope.Length; k++)
                    idx += sv[k] * strides[k];
                if (g[s] < vals[idx])
                {
                    vals[idx] = g[s];
                    bestLocal[idx] = s;
                }
            }

            var factor = new VeFactor
            {
                Scope = scope,
                Strides = strides,
                Values = vals,
                LocalBestState = bestLocal
            };
            moduleFactors[i] = factor;
            activeFactors.Add(factor);
        }

        var remaining = new HashSet<int>();
        foreach (var f in activeFactors)
            foreach (int c in f.Scope)
                remaining.Add(c);

        var elimStack = new List<ElimRecord>(remaining.Count);

        while (remaining.Count > 0)
        {
            // Min-fill / min-table-size elimination heuristic.
            int bestComp = -1;
            long bestSize = long.MaxValue;
            foreach (int c in remaining)
            {
                var union = new HashSet<int>();
                foreach (var f in activeFactors)
                    if (Array.IndexOf(f.Scope, c) >= 0)
                        foreach (int sc in f.Scope) union.Add(sc);
                long sz = 1;
                foreach (int sc in union)
                {
                    sz *= domains[sc];
                    if (sz > MaxVeTableSize) break;
                }
                if (sz < bestSize)
                {
                    bestSize = sz;
                    bestComp = c;
                }
            }

            if (bestSize > MaxVeTableSize)
                return (false, 0, [], true);

            remaining.Remove(bestComp);
            var involved = new List<VeFactor>();
            var untouched = new List<VeFactor>();
            foreach (var f in activeFactors)
            {
                if (Array.IndexOf(f.Scope, bestComp) >= 0) involved.Add(f);
                else untouched.Add(f);
            }

            var unionSet = new SortedSet<int>();
            foreach (var f in involved)
                foreach (int sc in f.Scope)
                    if (sc != bestComp) unionSet.Add(sc);

            int[] remScope = unionSet.ToArray();
            var (remStrides, remSize) = ComputeStrides(remScope, domains);
            int compDom = domains[bestComp];

            // Precompute index mapping from (remAssignment, bestCompVal) -> each involved factor's flat index.
            int numInvolved = involved.Count;
            var remStrideInFactor = new int[numInvolved][];
            var compStrideInFactor = new int[numInvolved];
            for (int fi = 0; fi < numInvolved; fi++)
            {
                var f = involved[fi];
                remStrideInFactor[fi] = new int[remScope.Length];
                for (int r = 0; r < remScope.Length; r++)
                {
                    int pos = Array.IndexOf(f.Scope, remScope[r]);
                    remStrideInFactor[fi][r] = pos >= 0 ? f.Strides[pos] : 0;
                }
                int cpos = Array.IndexOf(f.Scope, bestComp);
                compStrideInFactor[fi] = f.Strides[cpos];
            }

            var newVals = new double[remSize];
            var bestArg = new int[remSize];
            Array.Fill(newVals, double.PositiveInfinity);
            Array.Fill(bestArg, -1);

            var remCoords = new int[remScope.Length];
            var baseFactorIdx = new int[numInvolved];

            for (int remIdx = 0; remIdx < remSize; remIdx++)
            {
                // Decode remCoords from remIdx.
                int tmp = remIdx;
                for (int r = 0; r < remScope.Length; r++)
                {
                    int d = domains[remScope[r]];
                    remCoords[r] = tmp % d;
                    tmp /= d;
                }
                for (int fi = 0; fi < numInvolved; fi++)
                {
                    int b = 0;
                    var map = remStrideInFactor[fi];
                    for (int r = 0; r < remScope.Length; r++)
                        b += remCoords[r] * map[r];
                    baseFactorIdx[fi] = b;
                }

                double bestV = double.PositiveInfinity;
                int bestCVal = -1;
                for (int cv = 0; cv < compDom; cv++)
                {
                    double sum = 0;
                    bool ok = true;
                    for (int fi = 0; fi < numInvolved; fi++)
                    {
                        double fv = involved[fi].Values[baseFactorIdx[fi] + cv * compStrideInFactor[fi]];
                        if (double.IsPositiveInfinity(fv)) { ok = false; break; }
                        sum += fv;
                    }
                    if (ok && sum < bestV)
                    {
                        bestV = sum;
                        bestCVal = cv;
                    }
                }

                newVals[remIdx] = bestV;
                bestArg[remIdx] = bestCVal;
            }

            elimStack.Add(new ElimRecord(bestComp, remScope, remStrides, bestArg));
            activeFactors = untouched;
            activeFactors.Add(new VeFactor { Scope = remScope, Strides = remStrides, Values = newVals });
        }

        double totalMargin = constantMargin;
        foreach (var f in activeFactors)
        {
            if (f.Values.Length == 0 || double.IsPositiveInfinity(f.Values[0]))
                return (false, 0, [], false);
            totalMargin += f.Values[0];
        }

        // Backtrack shared component values.
        var compVal = new int[numShared];
        Array.Fill(compVal, -1);
        for (int k = elimStack.Count - 1; k >= 0; k--)
        {
            var rec = elimStack[k];
            int idx = 0;
            for (int r = 0; r < rec.RemainingScope.Length; r++)
                idx += compVal[rec.RemainingScope[r]] * rec.RemainingStrides[r];
            int cv = rec.BestCompValue[idx];
            if (cv < 0) return (false, 0, [], false);
            compVal[rec.Component] = cv;
        }

        // Recover optimal local state per module.
        for (int i = 0; i < m; i++)
        {
            var f = moduleFactors[i];
            if (f is null) continue;
            int idx = 0;
            for (int k = 0; k < f.Scope.Length; k++)
                idx += compVal[f.Scope[k]] * f.Strides[k];
            int localS = f.LocalBestState![idx];
            if (localS < 0) return (false, 0, [], false);
            tuple[i] = localS;
        }

        return (true, -totalMargin, tuple, false);
    }

    private static (int[] Strides, int Size) ComputeStrides(int[] scope, int[] domains)
    {
        var strides = new int[scope.Length];
        long size = 1;
        for (int k = 0; k < scope.Length; k++)
        {
            strides[k] = (int)size;
            size *= domains[scope[k]];
            if (size > MaxVeTableSize)
                return (strides, MaxVeTableSize + 1);
        }
        return (strides, (int)size);
    }

    /// <summary>
    /// Pure C# Revised Simplex solver on the Dual LP:
    ///   max_{y >= 0} b^T y  s.t.  A^T y = c
    /// where adding a primal cutting plane a^T w >= b appends one sparse column (a, b).
    /// </summary>
    private sealed class DualColumnGenLp
    {
        private readonly int _n;
        private readonly double[] _c;
        private readonly List<(int[] Indices, double[] Values, double Rhs)> _cols = new();
        private readonly int[] _basis;
        private readonly double[] _yB;
        private readonly double[][] _bInv;
        private readonly double[] _w;
        private int _pivotsSinceRefactor;

        public DualColumnGenLp(int n, double[] c, double bigM)
        {
            _n = n;
            _c = (double[])c.Clone();
            _basis = new int[n];
            _yB = new double[n];
            _bInv = new double[n][];
            _w = new double[n];

            // Columns 0..n-1: +e_j with rhs = -M (primal w_j >= -M).
            for (int j = 0; j < n; j++)
                _cols.Add(([j], [1.0], -bigM));
            // Columns n..2n-1: -e_j with rhs = -M (primal w_j <= +M).
            for (int j = 0; j < n; j++)
                _cols.Add(([j], [-1.0], -bigM));

            for (int j = 0; j < n; j++)
            {
                _basis[j] = j;
                _yB[j] = _c[j];
                _bInv[j] = new double[n];
                _bInv[j][j] = 1.0;
                _w[j] = -bigM;
            }
        }

        public double[] PrimalW => _w;

        public void AddColumn(int[] indices, double[] values, double rhs) =>
            _cols.Add((indices, values, rhs));

        public int SolveMaster(int maxPivots)
        {
            const double rcTol = 1e-9;
            const double pivTol = 1e-10;
            int pivots = 0;
            int degenerateStreak = 0;
            bool useBland = false;
            var d = new double[_n];

            RecomputePrimalW();

            while (pivots < maxPivots)
            {
                // Price all columns.
                int enter = -1;
                double bestRc = rcTol;
                int colCount = _cols.Count;

                for (int q = 0; q < colCount; q++)
                {
                    var (idx, val, rhs) = _cols[q];
                    double dot = 0;
                    for (int k = 0; k < idx.Length; k++)
                        dot += val[k] * _w[idx[k]];
                    double rc = rhs - dot;
                    if (rc > bestRc)
                    {
                        enter = q;
                        if (useBland) break;
                        bestRc = rc;
                    }
                }

                if (enter < 0)
                    break;

                // Compute pivot direction d = B^{-1} * a_enter.
                var (eIdx, eVal, _) = _cols[enter];
                for (int r = 0; r < _n; r++)
                {
                    double sum = 0;
                    var row = _bInv[r];
                    for (int k = 0; k < eIdx.Length; k++)
                        sum += row[eIdx[k]] * eVal[k];
                    d[r] = sum;
                }

                // Ratio test with anti-cycling tie-break by smallest basis index.
                int leave = -1;
                double minRatio = double.PositiveInfinity;
                for (int r = 0; r < _n; r++)
                {
                    if (d[r] <= pivTol) continue;
                    double ratio = _yB[r] / d[r];
                    if (ratio < minRatio - 1e-12 ||
                        (Math.Abs(ratio - minRatio) <= 1e-12 && (leave < 0 || _basis[r] < _basis[leave])))
                    {
                        minRatio = ratio;
                        leave = r;
                    }
                }

                if (leave < 0)
                    throw new InvalidOperationException("Factored LP dual is unbounded (primal infeasible).");

                if (minRatio <= 1e-12)
                {
                    degenerateStreak++;
                    if (degenerateStreak >= 30) useBland = true;
                }
                else
                {
                    degenerateStreak = 0;
                    useBland = false;
                }

                // Pivot update.
                double piv = d[leave];
                double invPiv = 1.0 / piv;
                double yLeave = _yB[leave] * invPiv;
                var pivRow = _bInv[leave];
                for (int j = 0; j < _n; j++)
                    pivRow[j] *= invPiv;
                _yB[leave] = yLeave;

                for (int r = 0; r < _n; r++)
                {
                    if (r == leave) continue;
                    double factor = d[r];
                    if (Math.Abs(factor) < 1e-16) continue;
                    _yB[r] -= factor * yLeave;
                    if (_yB[r] < 0 && _yB[r] > -1e-11) _yB[r] = 0;
                    var row = _bInv[r];
                    for (int j = 0; j < _n; j++)
                        row[j] -= factor * pivRow[j];
                }

                _basis[leave] = enter;
                pivots++;
                _pivotsSinceRefactor++;

                if (_pivotsSinceRefactor >= 60 || Math.Abs(piv) < 1e-5)
                {
                    Refactorize();
                    _pivotsSinceRefactor = 0;
                }

                RecomputePrimalW();
            }

            return pivots;
        }

        private void RecomputePrimalW()
        {
            Array.Clear(_w);
            for (int r = 0; r < _n; r++)
            {
                double bR = _cols[_basis[r]].Rhs;
                if (bR == 0) continue;
                var row = _bInv[r];
                for (int j = 0; j < _n; j++)
                    _w[j] += bR * row[j];
            }
        }

        private void Refactorize()
        {
            // Invert B directly via Gauss-Jordan with partial pivoting.
            var aug = new double[_n][];
            for (int r = 0; r < _n; r++)
            {
                aug[r] = new double[2 * _n];
                aug[r][_n + r] = 1.0;
            }
            for (int col = 0; col < _n; col++)
            {
                var (idx, val, _) = _cols[_basis[col]];
                for (int k = 0; k < idx.Length; k++)
                    aug[idx[k]][col] = val[k];
            }

            for (int col = 0; col < _n; col++)
            {
                int pivRow = col;
                double maxVal = Math.Abs(aug[col][col]);
                for (int r = col + 1; r < _n; r++)
                {
                    double v = Math.Abs(aug[r][col]);
                    if (v > maxVal) { maxVal = v; pivRow = r; }
                }
                if (maxVal < 1e-13)
                    return; // Keep existing B^{-1} if nearly singular.
                if (pivRow != col)
                    (aug[col], aug[pivRow]) = (aug[pivRow], aug[col]);

                double inv = 1.0 / aug[col][col];
                var pRow = aug[col];
                for (int j = col; j < 2 * _n; j++)
                    pRow[j] *= inv;

                for (int r = 0; r < _n; r++)
                {
                    if (r == col) continue;
                    double f = aug[r][col];
                    if (Math.Abs(f) < 1e-16) continue;
                    var row = aug[r];
                    for (int j = col; j < 2 * _n; j++)
                        row[j] -= f * pRow[j];
                }
            }

            for (int r = 0; r < _n; r++)
            {
                Array.Copy(aug[r], _n, _bInv[r], 0, _n);
                double y = 0;
                for (int j = 0; j < _n; j++)
                    y += _bInv[r][j] * _c[j];
                _yB[r] = y < 0 && y > -1e-10 ? 0 : y;
            }
        }
    }
}
