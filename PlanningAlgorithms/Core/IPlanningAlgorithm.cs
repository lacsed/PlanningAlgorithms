using PlanningDES;

namespace PlanningAlgorithms.Core;

/// <summary>Plans a production order on a scheduling problem's global supervisor.</summary>
public interface IPlanningAlgorithm
{
    /// <summary>Short name used to identify the algorithm in results.</summary>
    string Name { get; }

    /// <summary>Describes the search objective and constraints.</summary>
    string Description { get; }

    /// <summary>Plans and evaluates the requested order, defaulting to one standard batch.</summary>
    PlanningResult Solve(ISchedulingProblem problem, PlanningOptions? options = null);
}
