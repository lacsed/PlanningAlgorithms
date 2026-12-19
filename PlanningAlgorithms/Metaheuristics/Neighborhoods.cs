using System;
using UltraDES;

namespace PlanningAlgorithms.Metaheuristics;

internal static class Neighborhoods
{
    internal static void Shake<T>(T[] word, Random rng, int neighborhood, int intensity)
    {
        for (int move = 0; move < intensity; move++)
        {
            int i = rng.Next(word.Length);
            int j = rng.Next(word.Length - 1);
            if (j >= i) j++;
            switch (neighborhood)
            {
                case 0: // N1: exchange
                    (word[i], word[j]) = (word[j], word[i]);
                    break;
                case 1: // N2: insertion
                    var item = word[i];
                    if (i < j) Array.Copy(word, i + 1, word, i, j - i);
                    else Array.Copy(word, j, word, j + 1, i - j);
                    word[j] = item;
                    break;
                case 2: // N3: 2-opt
                    Array.Reverse(word, Math.Min(i, j), Math.Abs(j - i) + 1);
                    break;
            }
        }
    }

    internal static Schedule Search(LsgeEvaluator lsge, Schedule initial, AbstractEvent[] unit,
        int copies, AbstractEvent[] residual, int iterations, out int improvements)
    {
        var rng = new Random(lsge.Options.Seed);
        var best = initial;
        int accepted = 0;
        ProductionMask? mask = null;
        Schedule? masked = null;

        Schedule? Evaluate(AbstractEvent[] order, Dispatch mode) => lsge.Evaluate(lsge.Demand, order, mode);
        void Accept(Schedule? candidate)
        {
            if (candidate is null || candidate.Makespan >= best.Makespan) return;
            best = candidate;
            accepted++;
        }

        if (copies > 1 && unit.Length > 1)
        {
            // Sample startup lengths before optimizing the production-phase bits.
            int stride = Math.Max(1, unit.Length / 32);
            for (int cut = 1; cut < unit.Length; cut += stride)
            {
                var seed = ProductionMask.Interleave(unit.Length, cut);
                var order = seed.Expand(unit, copies, residual);
                foreach (var mode in new[] { Dispatch.Available, Dispatch.LookAhead, Dispatch.Ordered })
                {
                    var candidate = Evaluate(order, mode);
                    if (candidate is null || masked is not null && candidate.Makespan >= masked.Makespan) continue;
                    mask = seed;
                    masked = candidate;
                }
            }
            Accept(masked);
        }

        // Five increasing shake radii, ten local trials (Gonçalves et al., section IV).
        // Keep the perturbed solution separate: descent may cross a worse intermediate point.
        int k = 1;
        for (int iteration = 0; iteration < iterations; iteration++)
        {
            int neighborhood = iteration % 3;
            bool maskedMove = mask is not null && iteration % 2 == 0;
            var mode = (Dispatch)((iteration / 2) % 3);
            var previous = best;
            if (maskedMove)
            {
                var source = mask!;
                var (bits, candidate) = Descend(source.Pattern, pattern =>
                    Evaluate(new ProductionMask(source.Cut, pattern).Expand(unit, copies, residual), mode));
                if (candidate is not null && candidate.Makespan < masked!.Makespan)
                {
                    mask = new(source.Cut, bits);
                    masked = candidate;
                    Accept(candidate);
                }
            }
            else
            {
                var (_, candidate) = Descend(best.Starts, order => Evaluate(order, mode));
                Accept(candidate);
            }
            k = best != previous ? 1 : k % 5 + 1;

            (T[], Schedule?) Descend<T>(T[] incumbent, Func<T[], Schedule?> score)
            {
                var local = (T[])incumbent.Clone();
                Shake(local, rng, neighborhood, k);
                var value = score(local);
                for (int trial = 0; trial < 10; trial++)
                {
                    var neighbor = (T[])local.Clone();
                    Shake(neighbor, rng, trial % 2 == 0 ? 2 : neighborhood, 1);
                    var improved = score(neighbor);
                    if (improved is null || value is not null && improved.Makespan >= value.Makespan) continue;
                    local = neighbor;
                    value = improved;
                }
                return (local, value);
            }
        }
        improvements = accepted;
        return best;
    }
}
