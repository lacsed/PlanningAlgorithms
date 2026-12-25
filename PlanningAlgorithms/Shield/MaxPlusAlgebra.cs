using System;

namespace PlanningAlgorithms.Shield;

/// <summary>
/// Self-contained max-plus algebra primitives (Karp's maximum cycle mean, Kleene star,
/// sub-eigenvector synthesis, and truncated-normal duration quantiles) following
/// Baccelli et al. (1992), Karp (1978), Gaubert (1995), and Addad (arXiv:2612.19992).
/// </summary>
public static class MaxPlusAlgebra
{
    /// <summary>Additive identity in the max-plus semiring (epsilon = -infinity).</summary>
    public const double Epsilon = double.NegativeInfinity;

    /// <summary>Default numerical tolerance for cycle-mean and sub-eigenvector checks.</summary>
    public const double DefaultTolerance = 1e-9;

    /// <summary>Creates an n x n max-plus identity matrix (0 on diagonal, -infinity off-diagonal).</summary>
    public static double[,] Identity(int n)
    {
        var m = new double[n, n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                m[i, j] = i == j ? 0.0 : Epsilon;
        return m;
    }

    /// <summary>Creates an n x n matrix filled with epsilon (-infinity).</summary>
    public static double[,] Zeros(int n)
    {
        var m = new double[n, n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                m[i, j] = Epsilon;
        return m;
    }

    /// <summary>Entrywise max-plus addition (A (+) B)_{ij} = max(A_{ij}, B_{ij}).</summary>
    public static double[,] Add(double[,] a, double[,] b)
    {
        int n = a.GetLength(0);
        var c = new double[n, n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                c[i, j] = Math.Max(a[i, j], b[i, j]);
        return c;
    }

    /// <summary>Max-plus matrix multiplication (A (x) B)_{ij} = max_k (A_{ik} + B_{kj}).</summary>
    public static double[,] Multiply(double[,] a, double[,] b)
    {
        int n = a.GetLength(0);
        var c = Zeros(n);
        for (int i = 0; i < n; i++)
        {
            for (int k = 0; k < n; k++)
            {
                double aik = a[i, k];
                if (double.IsNegativeInfinity(aik)) continue;
                for (int j = 0; j < n; j++)
                {
                    double bkj = b[k, j];
                    if (double.IsNegativeInfinity(bkj)) continue;
                    double val = aik + bkj;
                    if (val > c[i, j]) c[i, j] = val;
                }
            }
        }
        return c;
    }

    /// <summary>Max-plus matrix-vector product (A (x) x)_i = max_k (A_{ik} + x_k).</summary>
    public static double[] MultiplyVector(double[,] a, double[] x)
    {
        int n = a.GetLength(0);
        var y = new double[n];
        for (int i = 0; i < n; i++)
        {
            double best = Epsilon;
            for (int k = 0; k < n; k++)
            {
                double aik = a[i, k];
                double xk = x[k];
                if (double.IsNegativeInfinity(aik) || double.IsNegativeInfinity(xk)) continue;
                double val = aik + xk;
                if (val > best) best = val;
            }
            y[i] = best;
        }
        return y;
    }

    /// <summary>Shifts every finite entry of A by -scalar: (A - scalar)_{ij} = A_{ij} - scalar.</summary>
    public static double[,] Shift(double[,] a, double scalar)
    {
        int n = a.GetLength(0);
        var res = new double[n, n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                res[i, j] = double.IsNegativeInfinity(a[i, j]) ? Epsilon : a[i, j] - scalar;
        return res;
    }

    /// <summary>
    /// Computes the maximum cycle mean lambda(A) in O(n^3) via Karp's algorithm (Karp, 1978).
    /// Handles reducible/disconnected graphs by seeding d[0, i] = 0 for all vertices i.
    /// Returns <see cref="Epsilon"/> if the precedence graph is acyclic.
    /// </summary>
    public static double KarpMaxCycleMean(double[,] a)
    {
        int n = a.GetLength(0);
        if (n == 0) return Epsilon;

        // d[k, i] = maximum weight of a walk of length k ending at vertex i
        var d = new double[n + 1, n];
        for (int i = 0; i < n; i++) d[0, i] = 0.0;
        for (int k = 1; k <= n; k++)
            for (int i = 0; i < n; i++)
                d[k, i] = Epsilon;

        for (int k = 1; k <= n; k++)
        {
            for (int i = 0; i < n; i++)
            {
                double best = Epsilon;
                for (int j = 0; j < n; j++)
                {
                    double w = a[i, j];
                    double prev = d[k - 1, j];
                    if (double.IsNegativeInfinity(w) || double.IsNegativeInfinity(prev)) continue;
                    double cand = prev + w;
                    if (cand > best) best = cand;
                }
                d[k, i] = best;
            }
        }

        double maxMean = Epsilon;
        for (int i = 0; i < n; i++)
        {
            if (double.IsNegativeInfinity(d[n, i])) continue;
            double minRatio = double.PositiveInfinity;
            for (int k = 0; k < n; k++)
            {
                if (double.IsNegativeInfinity(d[k, i])) continue;
                double ratio = (d[n, i] - d[k, i]) / (n - k);
                if (ratio < minRatio) minRatio = ratio;
            }
            if (double.IsFinite(minRatio) && minRatio > maxMean)
                maxMean = minRatio;
        }
        return maxMean;
    }

    /// <summary>
    /// Computes the Kleene star A* = I (+) A (+) A^2 (+) ... via tropical Floyd-Warshall in O(n^3).
    /// Returns null if A contains a circuit of weight greater than <paramref name="tolerance"/>.
    /// </summary>
    public static double[,]? TryKleeneStar(double[,] a, double tolerance = DefaultTolerance)
    {
        int n = a.GetLength(0);
        var dist = Identity(n);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                if (a[i, j] > dist[i, j])
                    dist[i, j] = a[i, j];

        for (int k = 0; k < n; k++)
        {
            if (dist[k, k] > tolerance) return null;
            for (int i = 0; i < n; i++)
            {
                double dik = dist[i, k];
                if (double.IsNegativeInfinity(dik)) continue;
                for (int j = 0; j < n; j++)
                {
                    double dkj = dist[k, j];
                    if (double.IsNegativeInfinity(dkj)) continue;
                    double via = dik + dkj;
                    if (via > dist[i, j]) dist[i, j] = via;
                }
            }
        }

        for (int i = 0; i < n; i++)
            if (dist[i, i] > tolerance)
                return null;

        return dist;
    }

    /// <summary>
    /// Computes a finite max-plus sub-eigenvector v = (A - period)* (x) 0 satisfying
    /// A (x) v &lt;= v + period (Addad, arXiv:2612.19992, Eq. 7).
    /// </summary>
    public static bool TryComputeSubEigenvector(
        double[,] a,
        double period,
        out double[]? subEigenvector,
        double tolerance = DefaultTolerance)
    {
        subEigenvector = null;
        double lambda = KarpMaxCycleMean(a);
        if (lambda > period + tolerance) return false;

        var shifted = Shift(a, period);
        var star = TryKleeneStar(shifted, tolerance);
        if (star is null) return false;

        int n = a.GetLength(0);
        var v = new double[n];
        for (int i = 0; i < n; i++)
        {
            double rowMax = Epsilon;
            for (int k = 0; k < n; k++)
                if (star[i, k] > rowMax) rowMax = star[i, k];
            if (!double.IsFinite(rowMax)) return false;
            v[i] = rowMax;
        }

        var av = MultiplyVector(a, v);
        for (int i = 0; i < n; i++)
            if (av[i] > v[i] + period + 1e-6)
                return false;

        subEigenvector = v;
        return true;
    }

    /// <summary>
    /// Exact closed-form quantile of the truncated normal multiplier N(1, cv^2) on [minFactor, maxFactor],
    /// matching PlanningDES's <c>TruncatedNormalDurationModel</c>.
    /// </summary>
    public static double TruncatedNormalMultiplierQuantile(
        double cv,
        double minFactor,
        double maxFactor,
        double quantile)
    {
        if (quantile <= 0.0) return minFactor;
        if (quantile >= 1.0) return maxFactor;
        if (cv <= 0.0) return Math.Clamp(1.0, minFactor, maxFactor);

        double zMin = (minFactor - 1.0) / cv;
        double zMax = (maxFactor - 1.0) / cv;
        double cdfMin = StandardNormalCdf(zMin);
        double cdfMax = StandardNormalCdf(zMax);
        double targetCdf = cdfMin + quantile * (cdfMax - cdfMin);
        double z = StandardNormalInverseCdf(Math.Clamp(targetCdf, 1e-15, 1.0 - 1e-15));
        return Math.Clamp(1.0 + cv * z, minFactor, maxFactor);
    }

    private static double StandardNormalCdf(double z) =>
        0.5 * (1.0 + Erf(z / Math.Sqrt(2.0)));

    private static double Erf(double x)
    {
        // Abramowitz & Stegun 7.1.26 (max error 1.5e-7)
        double sign = x < 0 ? -1.0 : 1.0;
        x = Math.Abs(x);
        const double a1 = 0.254829592, a2 = -0.284496736, a3 = 1.421413741;
        const double a4 = -1.453152027, a5 = 1.061405429, p = 0.3275911;
        double t = 1.0 / (1.0 + p * x);
        double y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * Math.Exp(-x * x);
        return sign * y;
    }

    private static double StandardNormalInverseCdf(double p)
    {
        // Peter J. Acklam's rational approximation (relative error < 1.15e-9)
        const double a1 = -3.969683028665376e+01, a2 = 2.209460984245205e+02, a3 = -2.759285104469687e+02;
        const double a4 = 1.383577518672690e+02, a5 = -3.066479806614716e+01, a6 = 2.506628277459239e+00;
        const double b1 = -5.447609879822406e+01, b2 = 1.615858368580409e+02, b3 = -1.556989798598866e+02;
        const double b4 = 6.680131188771972e+01, b5 = -1.328068155288572e+01;
        const double c1 = -7.784894002430293e-03, c2 = -3.223964580411365e-01, c3 = -2.400758277161838e+00;
        const double c4 = -2.549732539343734e+00, c5 = 4.374664141464968e+00, c6 = 2.938163982698783e+00;
        const double d1 = 7.784695709041462e-03, d2 = 3.224671290700398e-01, d3 = 2.445134137142996e+00;
        const double d4 = 3.754408661907416e+00;
        const double pLow = 0.02425, pHigh = 1.0 - pLow;

        if (p < pLow)
        {
            double q = Math.Sqrt(-2.0 * Math.Log(p));
            return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
                   ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
        }
        if (p <= pHigh)
        {
            double q = p - 0.5;
            double r = q * q;
            return (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
                   (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
        }
        {
            double q = Math.Sqrt(-2.0 * Math.Log(1.0 - p));
            return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
                    ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
        }
    }
}
