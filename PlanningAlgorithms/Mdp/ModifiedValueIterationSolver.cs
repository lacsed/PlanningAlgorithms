using System;
using System.Collections.Generic;
using System.Linq;

namespace PlanningAlgorithms.Mdp;

/// <summary>Solution of Modified Value Iteration: optimal values and action values.</summary>
public sealed class MviSolution
{
    internal MviSolution(SctMdpModel model, double gamma, double[] values, double[] waitValues, int iterations,
        double residual, double[]? uncontrollableWeights = null, double? controllableDiscount = null)
    {
        Model = model;
        Gamma = gamma;
        ControllableDiscount = controllableDiscount ?? gamma;
        Values = values;
        WaitValues = waitValues;
        Iterations = iterations;
        Residual = residual;
        UncontrollableWeights = uncontrollableWeights;
    }

    /// <summary>Solved model.</summary>
    public SctMdpModel Model { get; }

    /// <summary>Discount factor.</summary>
    public double Gamma { get; }

    /// <summary>Discount factor applied to controllable transitions (defaults to <see cref="Gamma"/>).</summary>
    public double ControllableDiscount { get; }

    /// <summary>Optimal state values <c>V*(x)</c>.</summary>
    public double[] Values { get; }

    /// <summary>Value of the aggregated uncontrollable action, or NaN when no uncontrollable event is enabled.</summary>
    public double[] WaitValues { get; }

    /// <summary>Number of Bellman sweeps performed.</summary>
    public int Iterations { get; }

    /// <summary>Final Bellman residual (infinity norm).</summary>
    public double Residual { get; }

    /// <summary>Uncontrollable event weights used when solving, or null for uniform weights.</summary>
    public double[]? UncontrollableWeights { get; }

    /// <summary>Action value <c>Q*(x, a)</c> of a controllable event, or null when it is disabled.</summary>
    public double? ControllableValue(int state, int eventId)
    {
        int next = Model.ControllableSuccessor(state, eventId);
        return next < 0 ? null : Model.Rewards[next] + ControllableDiscount * Values[next];
    }

    /// <summary>Action value of any enabled uncontrollable event (they share one distribution), or null.</summary>
    public double? UncontrollableValue(int state) => double.IsNaN(WaitValues[state]) ? null : WaitValues[state];

    /// <summary>Enabled events ordered by decreasing action value, ties broken by ordinal event name.</summary>
    public (int EventId, double Value)[] RankedActions(int state)
    {
        var list = new List<(int, double)>();
        var events = Model.ControllableEvents[state];
        var next = Model.ControllableNext[state];
        for (int i = 0; i < events.Length; i++)
            list.Add((events[i], Model.Rewards[next[i]] + ControllableDiscount * Values[next[i]]));
        if (!double.IsNaN(WaitValues[state]))
            foreach (int id in EnabledUncontrollableIds(state))
                list.Add((id, WaitValues[state]));
        return list.OrderByDescending(p => p.Item2).ThenBy(p => Model.Events[p.Item1].ToString(), StringComparer.Ordinal)
            .ToArray();
    }

    private IEnumerable<int> EnabledUncontrollableIds(int state) =>
        Model.UncontrollableEvents[state];
}

/// <summary>Modified Value Iteration (thesis Algorithm 1) with an infinity-norm stopping rule.</summary>
public static class ModifiedValueIterationSolver
{
    /// <summary>Default discount used by Daniel's mapping examples.</summary>
    public const double DefaultGamma = 0.7;

    /// <summary>Runs value iteration until the Bellman residual is at most <paramref name="tolerance"/>.</summary>
    /// <remarks>
    /// Gauss-Seidel sweeps are used; the fixed point is unique for <c>γ &lt; 1</c>.
    /// When <paramref name="uncontrollableWeights"/> is null, enabled uncontrollable events are weighted uniformly.
    /// When <paramref name="initialValues"/> is provided, value iteration warm-starts from it.
    /// </remarks>
    public static MviSolution Solve(SctMdpModel model, double gamma = DefaultGamma, double tolerance = 1e-12,
        int maxIterations = 1_000_000, double[]? uncontrollableWeights = null, double[]? initialValues = null, double? controllableDiscount = null)
    {
        ArgumentNullException.ThrowIfNull(model);
        if (!(gamma >= 0 && gamma < 1)) throw new ArgumentOutOfRangeException(nameof(gamma), "Gamma must be in [0, 1).");
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(tolerance);

        double[]? weightsCopy = null;
        if (uncontrollableWeights is not null)
        {
            if (uncontrollableWeights.Length != model.Events.Length)
                throw new ArgumentException(
                    $"Expected {model.Events.Length} event weights, got {uncontrollableWeights.Length}.",
                    nameof(uncontrollableWeights));
            weightsCopy = new double[uncontrollableWeights.Length];
            for (int e = 0; e < uncontrollableWeights.Length; e++)
            {
                double w = uncontrollableWeights[e];
                if (model.Uncontrollable[e] && (!double.IsFinite(w) || w <= 0))
                    throw new ArgumentOutOfRangeException(nameof(uncontrollableWeights),
                        $"Weight for uncontrollable event {model.Events[e]} must be finite and positive.");
                weightsCopy[e] = w;
            }
        }

        int n = model.StateCount;
        var v = new double[n];
        if (initialValues is not null)
        {
            if (initialValues.Length != n)
                throw new ArgumentException(
                    $"Expected {n} initial values, got {initialValues.Length}.",
                    nameof(initialValues));
            Array.Copy(initialValues, v, n);
        }

        var next = new double[n];
        double residual = double.PositiveInfinity;
        int iterations = 0;
        while (residual > tolerance && iterations < maxIterations)
        {
            double gammaC = controllableDiscount ?? gamma;
            residual = Sweep(model, gamma, gammaC, v, next, weightsCopy);
            (v, next) = (next, v);
            iterations++;
        }

        var wait = new double[n];
        for (int x = 0; x < n; x++) wait[x] = WaitValue(model, gamma, v, x, weightsCopy);
        return new MviSolution(model, gamma, v, wait, iterations, residual, weightsCopy, controllableDiscount);
    }

    private static double Sweep(SctMdpModel model, double gamma, double gammaC, double[] v, double[] result, double[]? weights)
    {
        double residual = 0;
        for (int x = 0; x < model.StateCount; x++)
        {
            double best = double.NegativeInfinity;
            var succ = model.ControllableNext[x];
            for (int i = 0; i < succ.Length; i++)
            {
                int y = succ[i];
                double q = model.Rewards[y] + gammaC * v[y];
                if (q > best) best = q;
            }
            double w = WaitValue(model, gamma, v, x, weights);
            if (!double.IsNaN(w) && w > best) best = w;
            if (double.IsNegativeInfinity(best)) best = 0;
            residual = Math.Max(residual, Math.Abs(best - v[x]));
            // Gauss-Seidel: later states in this sweep already see updated values.
            v[x] = best;
            result[x] = best;
        }
        return residual;
    }

    private static double WaitValue(SctMdpModel model, double gamma, double[] v, int x, double[]? weights)
    {
        var u = model.UncontrollableNext[x];
        if (u.Length == 0) return double.NaN;
        if (weights is null)
        {
            double sum = 0;
            foreach (int y in u) sum += model.Rewards[y] + gamma * v[y];
            return sum / u.Length;
        }

        var uEvents = model.UncontrollableEvents[x];
        double weightedSum = 0;
        double totalWeight = 0;
        for (int i = 0; i < u.Length; i++)
        {
            double w = weights[uEvents[i]];
            int y = u[i];
            weightedSum += w * (model.Rewards[y] + gamma * v[y]);
            totalWeight += w;
        }
        return totalWeight > 0 ? weightedSum / totalWeight : double.NaN;
    }
}
