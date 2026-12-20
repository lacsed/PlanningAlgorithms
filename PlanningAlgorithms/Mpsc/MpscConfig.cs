using System;
using System.Collections.Generic;
using UltraDES;

namespace PlanningAlgorithms.Mpsc;

/// <summary>
/// Configuration for Model Predictive Supervisory Control (MPSC) receding-horizon planning.
/// Based on M. P. Loures, "Hierarchical UTM via Model Predictive Supervisory Control" (PPGEE/UFMG, 2026),
/// Chapters 4, 7, and 8.
/// </summary>
public sealed record MpscConfig(
    int PredictionHorizon = 6,
    int ControlHorizon = 1,
    int BeamWidth = 64,
    int MaxExpandedNodesPerStep = 4000,
    double MakespanWeight = 1.0,
    double EnergyWeight = 0.0,
    double IdlePenaltyWeight = 0.05,
    double IncentiveWeight = 0.25,
    double NominalDeviationWeight = 0.0,
    bool UseModularSupervisors = false,
    IReadOnlySet<AbstractEvent>? ProhibitedEvents = null,
    IReadOnlySet<AbstractEvent>? IncentivizedEvents = null,
    IReadOnlyList<AbstractEvent>? NominalSequence = null)
{
    /// <summary>Validates horizon, beam, and weight bounds.</summary>
    public void Validate()
    {
        if (PredictionHorizon < 1)
            throw new ArgumentOutOfRangeException(nameof(PredictionHorizon), "Prediction horizon Np must be at least 1.");
        if (ControlHorizon < 1 || ControlHorizon > PredictionHorizon)
            throw new ArgumentOutOfRangeException(nameof(ControlHorizon), "Control horizon Nc must satisfy 1 <= Nc <= Np.");
        if (BeamWidth < 1)
            throw new ArgumentOutOfRangeException(nameof(BeamWidth), "Beam width must be at least 1.");
        if (MaxExpandedNodesPerStep < 1)
            throw new ArgumentOutOfRangeException(nameof(MaxExpandedNodesPerStep), "MaxExpandedNodesPerStep must be at least 1.");
        if (MakespanWeight < 0 || EnergyWeight < 0 || IdlePenaltyWeight < 0 || IncentiveWeight < 0 || NominalDeviationWeight < 0)
            throw new ArgumentOutOfRangeException(nameof(MakespanWeight), "Cost weights cannot be negative.");
    }
}
