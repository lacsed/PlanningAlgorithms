using System;
using System.Collections.Generic;
using UltraDES;

namespace PlanningAlgorithms.Decentralized;

/// <summary>
/// Synchronous stochastic consensus protocol over event-occurrence probability distributions
/// (M. P. Loures, PPGEE/UFMG, 2026, Section 5.3.3, Equations 5.13, 5.14, and 5.17).
/// </summary>
internal sealed class StochasticConsensusEngine
{
    private readonly int _agentCount;
    private readonly double _zeta;
    private readonly double _eta;
    private readonly int _maxIterations;
    private readonly double _tolerance;
    private readonly IReadOnlyList<HashSet<AbstractEvent>> _agentAlphabets;
    private readonly Dictionary<AbstractEvent, double>[] _prevLocalEmpirical;
    private readonly Dictionary<AbstractEvent, double>[] _prevConsensus;

    public StochasticConsensusEngine(
        IReadOnlyList<HashSet<AbstractEvent>> agentAlphabets,
        double zeta,
        double eta,
        int maxIterations,
        double tolerance)
    {
        _agentCount = Math.Max(1, agentAlphabets.Count);
        _agentAlphabets = agentAlphabets;
        _zeta = zeta;
        _eta = eta;
        _maxIterations = maxIterations;
        _tolerance = tolerance;

        _prevLocalEmpirical = new Dictionary<AbstractEvent, double>[_agentCount];
        _prevConsensus = new Dictionary<AbstractEvent, double>[_agentCount];
        for (int i = 0; i < _agentCount; i++)
        {
            _prevLocalEmpirical[i] = new Dictionary<AbstractEvent, double>();
            _prevConsensus[i] = new Dictionary<AbstractEvent, double>();
        }
    }

    public long ConsensusRounds { get; private set; }
    public long TotalConsensusIterations { get; private set; }
    public long AgreementRounds { get; private set; }

    public double AverageIterations => ConsensusRounds > 0
        ? (double)TotalConsensusIterations / ConsensusRounds
        : 0.0;

    public double AgreementRate => ConsensusRounds > 0
        ? (double)AgreementRounds / ConsensusRounds
        : 1.0;

    /// <summary>
    /// Runs synchronous stochastic consensus across all local agents for the current admissible action set
    /// and returns the aggregated hybrid probability distribution over actions.
    /// </summary>
    public double[] Synchronize(
        IReadOnlyList<AbstractEvent> candidates,
        double[][] localEmpiricalDistributions)
    {
        int m = candidates.Count;
        if (m == 0)
            return Array.Empty<double>();
        if (m == 1)
        {
            ConsensusRounds++;
            TotalConsensusIterations++;
            AgreementRounds++;
            return [1.0];
        }

        ConsensusRounds++;

        // Initialize p_i(k-1) aligned to current candidate set (uniform fallback for unseen events).
        var current = new double[_agentCount][];
        for (int i = 0; i < _agentCount; i++)
        {
            current[i] = new double[m];
            double sum = 0.0;
            for (int a = 0; a < m; a++)
            {
                double val = _prevConsensus[i].TryGetValue(candidates[a], out var p) ? p : localEmpiricalDistributions[i][a];
                current[i][a] = val;
                sum += val;
            }
            NormalizeInPlace(current[i], sum);
        }

        // Synchronous consensus iterations: p_i^{(r)} = (1 - zeta) * p_tilde_i + zeta * p_bar^{(r-1)} (Eq. 5.14)
        var mean = new double[m];
        var next = new double[_agentCount][];
        for (int i = 0; i < _agentCount; i++)
            next[i] = new double[m];

        int iterationsRun = 0;
        for (int iter = 0; iter < _maxIterations; iter++)
        {
            iterationsRun++;
            Array.Clear(mean);
            for (int i = 0; i < _agentCount; i++)
                for (int a = 0; a < m; a++)
                    mean[a] += current[i][a];

            double invN = 1.0 / _agentCount;
            for (int a = 0; a < m; a++)
                mean[a] *= invN;

            double maxDiff = 0.0;
            for (int i = 0; i < _agentCount; i++)
            {
                double sum = 0.0;
                for (int a = 0; a < m; a++)
                {
                    double updated = (1.0 - _zeta) * localEmpiricalDistributions[i][a] + _zeta * mean[a];
                    next[i][a] = updated;
                    sum += updated;
                }
                NormalizeInPlace(next[i], sum);

                double l1 = 0.0;
                for (int a = 0; a < m; a++)
                    l1 += Math.Abs(next[i][a] - mean[a]);
                if (l1 > maxDiff)
                    maxDiff = l1;
            }

            for (int i = 0; i < _agentCount; i++)
                Array.Copy(next[i], current[i], m);

            if (maxDiff < _tolerance)
                break;
        }

        TotalConsensusIterations += iterationsRun;

        // Compute hybrid estimate p_hat_i^k(sigma) via Eq. (5.17) and check consensus agreement.
        var aggregated = new double[m];
        int firstWinner = -1;
        bool allAgreed = true;

        for (int i = 0; i < _agentCount; i++)
        {
            int bestIdx = 0;
            double bestVal = double.NegativeInfinity;
            double hybridSum = 0.0;
            var hybrid = new double[m];

            for (int a = 0; a < m; a++)
            {
                var ev = candidates[a];
                double pCons = current[i][a];
                double val;
                if (_agentAlphabets[i].Contains(ev) && _prevLocalEmpirical[i].TryGetValue(ev, out var prevLocal))
                    val = _eta * pCons + (1.0 - _eta) * prevLocal;
                else
                    val = pCons;

                hybrid[a] = val;
                hybridSum += val;
            }

            NormalizeInPlace(hybrid, hybridSum);

            for (int a = 0; a < m; a++)
            {
                aggregated[a] += hybrid[a];
                if (hybrid[a] > bestVal)
                {
                    bestVal = hybrid[a];
                    bestIdx = a;
                }

                // Store for next round k+1
                _prevConsensus[i][candidates[a]] = current[i][a];
                _prevLocalEmpirical[i][candidates[a]] = localEmpiricalDistributions[i][a];
            }

            if (i == 0)
                firstWinner = bestIdx;
            else if (bestIdx != firstWinner)
                allAgreed = false;
        }

        if (allAgreed)
            AgreementRounds++;

        double aggSum = 0.0;
        for (int a = 0; a < m; a++)
            aggSum += aggregated[a];
        NormalizeInPlace(aggregated, aggSum);

        return aggregated;
    }

    private static void NormalizeInPlace(double[] vector, double sum)
    {
        if (sum > 1e-12)
        {
            double inv = 1.0 / sum;
            for (int i = 0; i < vector.Length; i++)
                vector[i] *= inv;
        }
        else
        {
            double uniform = 1.0 / vector.Length;
            for (int i = 0; i < vector.Length; i++)
                vector[i] = uniform;
        }
    }
}
