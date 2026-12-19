using System.Collections.Generic;
using PlanningDES;

namespace PlanningAlgorithms.Core;

/// <summary>Production order, search settings and replay models for one planning run.</summary>
public sealed class PlanningOptions
{
    /// <summary>Number of standard batches, unless a named order is supplied.</summary>
    public int Products { get; init; } = 1;

    /// <summary>Quantities by product name for an <see cref="IMultiProductProblem"/>.</summary>
    public IReadOnlyDictionary<string, int>? ProductBatch { get; init; }

    /// <summary>Consider only controllable events when at least one can fire.</summary>
    public bool ControllableFirst { get; init; } = true;

    /// <summary>When true and the problem implements IModularSchedulingProblem, search over modular local supervisors without composing a monolithic supervisor.</summary>
    public bool UseModularSupervisors { get; init; } = false;

    /// <summary>Check the replayed sequence against the supervisor and production order.</summary>
    public bool ValidateResult { get; init; } = true;

    /// <summary>Seed for reproducible duration sampling.</summary>
    public int Seed { get; init; } = 42;

    /// <summary>Optional search time budget in milliseconds, excluding result replay.</summary>
    public int? MaxTimeMs { get; init; }

    /// <summary>Expand frontiers larger than this threshold in parallel.</summary>
    public int ParallelThreshold { get; init; } = 200;

    /// <summary>Duration model for replay, or null to use nominal times.</summary>
    public IDurationModel? DurationModel { get; init; }

    /// <summary>Energy model for replay, or null to use the problem's profile if available.</summary>
    public EnergyProfile? EnergyProfile { get; init; }
}
