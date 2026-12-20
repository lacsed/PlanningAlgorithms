using System;

namespace PlanningAlgorithms.Decentralized;

/// <summary>
/// Configuration for Decentralized Adaptive Coordination combining Supervisor Localization,
/// local MDPs, and Stochastic Consensus (M. P. Loures, PPGEE/UFMG, 2026, Chapter 5, Algorithm 2).
/// </summary>
public sealed record DecentralizedConsensusConfig(
    int Episodes = 200,
    double LearningRate = 0.25,
    double DiscountFactor = 1.0,
    double InitialEpsilon = 0.35,
    double MinEpsilon = 0.02,
    double ConsensusMixingParameter = 0.5,
    double LocalBlendParameter = 0.6,
    int MaxConsensusIterations = 5,
    double ConsensusTolerance = 1e-3,
    double SoftmaxTemperature = 1.0,
    bool UseModularSupervisors = true,
    int Seed = 42)
{
    /// <summary>Validates all learning and consensus hyperparameters.</summary>
    public void Validate()
    {
        if (Episodes < 0)
            throw new ArgumentOutOfRangeException(nameof(Episodes), "Episodes cannot be negative.");
        if (LearningRate is <= 0 or > 1)
            throw new ArgumentOutOfRangeException(nameof(LearningRate), "LearningRate alpha must be in (0, 1].");
        if (DiscountFactor is < 0 or > 1)
            throw new ArgumentOutOfRangeException(nameof(DiscountFactor), "DiscountFactor gamma must be in [0, 1].");
        if (InitialEpsilon is < 0 or > 1 || MinEpsilon is < 0 or > 1)
            throw new ArgumentOutOfRangeException(nameof(InitialEpsilon), "Epsilon bounds must be in [0, 1].");
        if (ConsensusMixingParameter is <= 0 or >= 1)
            throw new ArgumentOutOfRangeException(nameof(ConsensusMixingParameter), "Consensus mixing zeta must be in (0, 1).");
        if (LocalBlendParameter is < 0 or > 1)
            throw new ArgumentOutOfRangeException(nameof(LocalBlendParameter), "Local blend eta must be in [0, 1].");
        if (MaxConsensusIterations < 1)
            throw new ArgumentOutOfRangeException(nameof(MaxConsensusIterations), "MaxConsensusIterations must be at least 1.");
        if (ConsensusTolerance <= 0)
            throw new ArgumentOutOfRangeException(nameof(ConsensusTolerance), "ConsensusTolerance must be positive.");
        if (SoftmaxTemperature <= 0)
            throw new ArgumentOutOfRangeException(nameof(SoftmaxTemperature), "SoftmaxTemperature must be positive.");
    }
}
