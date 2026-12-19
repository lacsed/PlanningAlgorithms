using System.Collections.Generic;
using PlanningDES.Simulation;
using UltraDES;

namespace PlanningAlgorithms.Core;

/// <summary>A planned schedule and the measurements from its timed replay.</summary>
/// <param name="AlgorithmName">Name of the planner that produced the schedule.</param>
/// <param name="Sequence">Events in firing order, including uncontrollable completions.</param>
/// <param name="Makespan">Final simulated time.</param>
/// <param name="TotalEnergy">Total energy charged during replay.</param>
/// <param name="ElapsedMilliseconds">Wall-clock time spent searching, in milliseconds.</param>
/// <param name="NodesExplored">Number of search nodes expanded.</param>
/// <param name="Metrics">Statistics calculated from the replay.</param>
/// <param name="Validation">Constraint checks, if requested.</param>
/// <param name="Trace">Timed firing and resource activity history.</param>
/// <param name="Metadata">Optional algorithm-specific diagnostics.</param>
public sealed record PlanningResult(
    string AlgorithmName,
    AbstractEvent[] Sequence,
    float Makespan,
    double TotalEnergy,
    double ElapsedMilliseconds,
    long NodesExplored,
    ScheduleMetrics? Metrics = null,
    ValidationResult? Validation = null,
    SimulationTrace? Trace = null,
    IReadOnlyDictionary<string, object>? Metadata = null);
