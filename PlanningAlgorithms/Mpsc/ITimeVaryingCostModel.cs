using System;
using System.Collections.Generic;
using PlanningDES;
using UltraDES;

namespace PlanningAlgorithms.Mpsc;

/// <summary>Context passed to <see cref="ITimeVaryingCostModel.EvaluateStepCost"/> for a candidate horizon transition.</summary>
public readonly record struct MpscTransitionContext(
    AbstractEvent Event,
    double CurrentTime,
    double NextTime,
    double DeltaTime,
    double DeltaEnergy,
    int HorizonStep,
    int PredictionHorizon,
    int GlobalStepIndex,
    uint RemainingControllables,
    int ActiveTasks,
    MpscConfig Config);

/// <summary>Context passed to <see cref="ITimeVaryingCostModel.EvaluateTerminalCost"/> at the end of the prediction horizon.</summary>
public readonly record struct MpscTerminalContext(
    double ElapsedTime,
    uint RemainingControllables,
    double RemainingWorkLowerBound,
    int ActiveTasks,
    bool IsGoalState,
    MpscConfig Config);

/// <summary>
/// Plug-in multi-objective and time-varying cost model for Model Predictive Supervisory Control (MPSC).
/// </summary>
public interface ITimeVaryingCostModel
{
    /// <summary>Evaluates the incremental cost of taking a transition at the given simulation time and horizon step.</summary>
    double EvaluateStepCost(in MpscTransitionContext context);

    /// <summary>Evaluates the terminal cost-to-go estimate at the end of the receding prediction horizon.</summary>
    double EvaluateTerminalCost(in MpscTerminalContext context);
}

/// <summary>
/// Default multi-objective MPSC cost model combining elapsed time, energy, idleness penalty,
/// early-event incentives (Loures 2026, Eq. 7.17), and nominal-string deviation penalties (Eq. 8.44).
/// </summary>
public sealed class DefaultMpscCostModel : ITimeVaryingCostModel
{
    /// <inheritdoc/>
    public double EvaluateStepCost(in MpscTransitionContext context)
    {
        var cfg = context.Config;
        double cost = cfg.MakespanWeight * context.DeltaTime
            + cfg.EnergyWeight * context.DeltaEnergy;

        // Penalize idle waiting when no task is active while work remains.
        if (context.ActiveTasks == 0 && context.RemainingControllables > 0 && context.DeltaTime > 0)
            cost += cfg.IdlePenaltyWeight * context.DeltaTime;

        // Reward early execution of incentivized events: -lambda_I * (H - l) * u_{l,i} (Eq. 7.17).
        if (cfg.IncentiveWeight > 0 && cfg.IncentivizedEvents is { Count: > 0 } && cfg.IncentivizedEvents.Contains(context.Event))
        {
            int weight = Math.Max(1, context.PredictionHorizon - context.HorizonStep);
            cost -= cfg.IncentiveWeight * weight;
        }

        // Penalize deviation from nominal event string s_nom (Eq. 8.44a, 8.43).
        if (cfg.NominalDeviationWeight > 0 && cfg.NominalSequence is { Count: > 0 } nom)
        {
            int idx = context.GlobalStepIndex + context.HorizonStep;
            bool matchesNominal = idx < nom.Count && nom[idx].Equals(context.Event);
            if (!matchesNominal)
                cost += cfg.NominalDeviationWeight;
        }

        return cost;
    }

    /// <inheritdoc/>
    public double EvaluateTerminalCost(in MpscTerminalContext context)
    {
        if (context.IsGoalState)
            return 0.0;

        var cfg = context.Config;
        // Admissible remaining work lower bound plus mild progress guidance toward completing remaining starts.
        return cfg.MakespanWeight * context.RemainingWorkLowerBound
            + 0.01 * context.RemainingControllables;
    }
}

/// <summary>
/// Time-varying MPSC cost model inspired by Loures (2026), Section 4.2.3 (Eq. 4.3),
/// where operational, energy, and event priority costs vary explicitly with simulation time t.
/// </summary>
public sealed class TimeVaryingPriorityCostModel : ITimeVaryingCostModel
{
    private readonly Func<AbstractEvent, double, double> _timeVaryingEventCost;
    private readonly double _timeEscalationRate;
    private readonly double _idleScalingKappa;

    /// <summary>
    /// Creates a time-varying cost model.
    /// </summary>
    /// <param name="timeVaryingEventCost">
    /// Function mapping <c>(event, simulationTime)</c> to a time-dependent priority or tariff cost.
    /// </param>
    /// <param name="timeEscalationRate">
    /// Non-negative escalation factor modulating <c>(1 + rate * t)</c> growth over simulation time <c>t</c>.
    /// </param>
    /// <param name="idleScalingKappa">Idle penalty multiplier kappa &gt;= 1 (Eq. 4.3).</param>
    public TimeVaryingPriorityCostModel(
        Func<AbstractEvent, double, double>? timeVaryingEventCost = null,
        double timeEscalationRate = 0.02,
        double idleScalingKappa = 1.5)
    {
        if (timeEscalationRate < 0)
            throw new ArgumentOutOfRangeException(nameof(timeEscalationRate), "Time escalation rate cannot be negative.");
        if (idleScalingKappa < 1.0)
            throw new ArgumentOutOfRangeException(nameof(idleScalingKappa), "Idle scaling factor kappa must be at least 1.0.");

        _timeVaryingEventCost = timeVaryingEventCost ?? ((_, _) => 0.0);
        _timeEscalationRate = timeEscalationRate;
        _idleScalingKappa = idleScalingKappa;
    }

    /// <inheritdoc/>
    public double EvaluateStepCost(in MpscTransitionContext context)
    {
        var cfg = context.Config;
        double timeFactor = 1.0 + _timeEscalationRate * context.NextTime;

        double cost = cfg.MakespanWeight * context.DeltaTime * timeFactor
            + cfg.EnergyWeight * context.DeltaEnergy * timeFactor
            + _timeVaryingEventCost(context.Event, context.NextTime);

        if (context.ActiveTasks == 0 && context.RemainingControllables > 0 && context.DeltaTime > 0)
            cost += cfg.IdlePenaltyWeight * _idleScalingKappa * context.DeltaTime * timeFactor;

        if (cfg.IncentiveWeight > 0 && cfg.IncentivizedEvents is { Count: > 0 } && cfg.IncentivizedEvents.Contains(context.Event))
        {
            int weight = Math.Max(1, context.PredictionHorizon - context.HorizonStep);
            cost -= cfg.IncentiveWeight * weight;
        }

        if (cfg.NominalDeviationWeight > 0 && cfg.NominalSequence is { Count: > 0 } nom)
        {
            int idx = context.GlobalStepIndex + context.HorizonStep;
            if (idx >= nom.Count || !nom[idx].Equals(context.Event))
                cost += cfg.NominalDeviationWeight;
        }

        return cost;
    }

    /// <inheritdoc/>
    public double EvaluateTerminalCost(in MpscTerminalContext context)
    {
        if (context.IsGoalState)
            return 0.0;

        double timeFactor = 1.0 + _timeEscalationRate * context.ElapsedTime;
        return context.Config.MakespanWeight * context.RemainingWorkLowerBound * timeFactor
            + 0.01 * context.RemainingControllables;
    }
}
