// Finite 3D anisotropic Voronoi cells, one bounded packing per citrus segment.
// The two blade planes operate only after the uncut cells have been saved.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

struct Point {
    double x, y, z;
    Point operator+(Point p) const { return {x + p.x, y + p.y, z + p.z}; }
    Point operator-(Point p) const { return {x - p.x, y - p.y, z - p.z}; }
    Point operator*(double s) const { return {x * s, y * s, z * s}; }
    double dot(Point p) const { return x * p.x + y * p.y + z * p.z; }
    double length2() const { return dot(*this); }
    Point cross(Point b) const {
        return {y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x};
    }
};
struct Face {
    int plane;
    std::vector<Point> ring;
};
using Cell = std::vector<Face>;
const double pi = std::acos(-1.);
const double R = 34.6, H = 31.8, core = 1.82;
constexpr double back = -2.41, front = 4.52;
constexpr int wedges = 10;
// Thickness at equator in radians, normalized to a full revolution by the
// mapper.
constexpr double angles[] = {.67, .59, .71, .536, .781, .568, .66, .478, .708, .59};
constexpr double stretch[] = {3.63, 3.02, 3.72, 2.91, 3.42, 3.25, 2.77, 3.43, 3.66, 3.31};
constexpr double sizes[] = {1.74, 1.52, 1.89, 1.67, 1.48, 1.86, 1.53, 1.79, 1.59, 1.92};
constexpr double eps = 1.e-10;
Cell box(double half) {
    Point p[8];
    for (int i = 0; i < 8; i++)
        p[i] = Point{i & 1 ? half : -half, i & 2 ? half : -half, i & 4 ? half : -half};
    Cell c;
    for (auto f : std::vector<std::array<int, 4>>{{0, 2, 3, 1},
                                                  {4, 5, 7, 6},
                                                  {0, 1, 5, 4},
                                                  {2, 6, 7, 3},
                                                  {0, 4, 6, 2},
                                                  {1, 3, 7, 5}}) {
        c.push_back({-999, {p[f[0]], p[f[1]], p[f[2]], p[f[3]]}});
    }
    return c;
}
void clip(Cell &c, Point normal, double h, int id) {
    if (c.empty())
        return;
    bool in = false, out = false;
    for (auto &f : c)
        for (auto &p : f.ring) {
            double d = normal.dot(p) - h;
            if (d > eps)
                out = true;
            else
                in = true;
        }
    if (!out)
        return;
    if (!in) {
        c.clear();
        return;
    }
    std::vector<Point> rim;
    for (auto &f : c) {
        bool crossed = false;
        for (auto &p : f.ring)
            if (normal.dot(p) > h + eps) {
                crossed = true;
                break;
            }
        if (!crossed)
            continue;
        std::vector<Point> ring;
        Point a = f.ring.back();
        double l = normal.dot(a) - h;
        for (Point b : f.ring) {
            double r = normal.dot(b) - h;
            if ((l > eps) != (r > eps)) {
                Point p = a + (b - a) * (l / (l - r));
                ring.push_back(p);
                bool have = false;
                for (auto q : rim)
                    if ((q - p).length2() < 1.e-17) {
                        have = true;
                        break;
                    }
                if (!have)
                    rim.push_back(p);
            }
            if (r <= eps)
                ring.push_back(b);
            a = b;
            l = r;
        }
        f.ring = std::move(ring);
    }
    std::erase_if(c, [](const Face &f) { return f.ring.size() < 3; });
    if (rim.size() >= 3) {
        Point m{};
        for (auto p : rim)
            m = m + p;
        m = m * (1. / rim.size());
        Point u = normal.cross(std::abs(normal.z) < .83 * std::sqrt(normal.length2())
                                   ? Point{0, 0, 1}
                                   : Point{1, 0, 0});
        Point v = normal.cross(u);
        std::sort(rim.begin(), rim.end(), [&](Point a, Point b) {
            a = a - m;
            b = b - m;
            return std::atan2(a.dot(v), a.dot(u)) < std::atan2(b.dot(v), b.dot(u));
        });
        c.push_back({id, std::move(rim)});
    }
}
struct Seed {
    Point p;
    double weight;
};
struct Segment {
    double sx, sy, sz, slope;
    std::vector<Seed> seeds;
    std::vector<Cell> cells;
    Cell volume;
    explicit Segment(int k)
        : sx(stretch[k]), sy(1), sz(1.29 + .17 * std::sin(2.87 * k)), slope(.5 * angles[k]) {
        // x is distance from the axis, y is arc length, z follows the stem.
        // Build the whole equatorial-to-polar wedge before any filling.
        volume = box(50);
        clip(volume, {-1, 0, 0}, -core / sx, -1);
        clip(volume, {-slope * sx, sy, 0}, 0, -2);
        clip(volume, {-slope * sx, -sy, 0}, 0, -3);
        for (int i = -36; i <= 36; i++) {
            double a = i * pi / 72;
            clip(volume, {std::cos(a) * sx / R, 0, std::sin(a) * sz / H}, 1, -4);
        }
        std::mt19937 gen(341574 + 1737 * k);
        std::uniform_real_distribution<double> rng(0., 1.);
        auto unit = [&] { return 2 * rng(gen) - 1; };
        const int number =
            int((2.3625 * 4 * slope * R * R * H / 3) / (sizes[k] * sx * sy * sz));
        while (seeds.size() < size_t(number)) {
            double x = core + (R - core) * rng(gen), y = slope * R * unit(), z = H * unit();
            if (x * x / (R * R) + z * z / (H * H) > 1 || std::abs(y) >= x * slope)
                continue;
            const double d = std::hypot(x / R, z / H);
            if (rng(gen) > .55 + .39 * std::pow(d, 6) + .06 * std::cos(1.5 * y + .3 * x))
                continue;
            seeds.push_back({{x / sx, y / sy, z / sz}, 0});
        }
        cells.resize(number);
        solve();
        // Relax in three dimensions once, retaining real, non-uniform sizes.
        for (int i = 0; i < number; i++) {
            Point center{};
            int n = 0;
            for (auto &f : cells[i])
                for (auto p : f.ring) {
                    center = center + p;
                    n++;
                }
            if (n == 0)
                throw std::runtime_error("empty initial cell");
            seeds[i].p = seeds[i].p * .52 + center * (.48 / n);
            seeds[i].weight = .021 * unit();
        }
        solve();
    }
    void solve() {
        for (int i = 0; i < int(seeds.size()); i++) {
            Point a = seeds[i].p;
            double weight = seeds[i].weight;
            Cell c = volume;
            std::vector<std::pair<double, int>> neighbors;
            for (int j = 0; j < int(seeds.size()); j++)
                if (j != i) {
                    double d = (seeds[j].p - a).length2();
                    if (d < 30.)
                        neighbors.emplace_back(d, j);
                }
            std::sort(neighbors.begin(), neighbors.end());
            double cutoff = 1.e30;
            auto apply = [&](double dd, int j) {
                Point b = seeds[j].p;
                Point n = b - a;
                clip(c, n, n.dot(a) + .5 * (dd + weight - seeds[j].weight), j);
            };
            for (int u = 0; u < int(neighbors.size()); u++) {
                if (u == 13 || u == 25 || u == 60) {
                    double d2 = 0;
                    for (auto &f : c)
                        for (auto p : f.ring)
                            d2 = std::max(d2, (p - a).length2());
                    cutoff = 4 * d2 + .17;
                }
                auto [d, j] = neighbors[u];
                if (d > cutoff)
                    break;
                apply(d, j);
            }
            if (cutoff >= 30. && !c.empty())
                for (int j = 0; j < int(seeds.size()); j++) {
                    double d = (seeds[j].p - a).length2();
                    if (d >= 30. && d < cutoff)
                        apply(d, j);
                }
            cells[i] = std::move(c);
        }
    }
    Point local(Point p) const { return {p.x * sx, p.y * sy, p.z * sz}; }
};
// Private, native-endian exchange with citrus.py in the same build.
// The header has two int32 counts (faces, points). Each face stores its
// sector, cell, clipping plane and corner count, followed after all faces
// by the float32 coordinates in face order.
struct Archive {
    std::vector<std::array<std::int32_t, 4>> faces;
    std::vector<std::array<float, 3>> pts;
    void add(const Segment &seg, int k, int idx, const Cell &cell) {
        for (auto &f : cell) {
            if (f.plane == -999)
                throw std::runtime_error("unbounded");
            faces.push_back({k, idx, f.plane, int(f.ring.size())});
            for (auto p : f.ring) {
                Point q = seg.local(p);
                pts.push_back({float(q.x), float(q.y), float(q.z)});
            }
        }
    }
    void save(std::filesystem::path p) {
        std::ofstream stream(p, std::ios::binary);
        std::int32_t info[] = {int(faces.size()), int(pts.size())};
        stream.write(reinterpret_cast<const char *>(info), sizeof info);
        stream.write(reinterpret_cast<const char *>(faces.data()),
                     faces.size() * sizeof(faces[0]));
        stream.write(reinterpret_cast<const char *>(pts.data()), pts.size() * sizeof(pts[0]));
        if (!stream)
            throw std::runtime_error("archive write failed");
    }
};
int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    std::filesystem::path out = argv[1];
    std::filesystem::create_directories(out);
    std::vector<Segment> sg;
    sg.reserve(wedges);
    for (int i = 0; i < wedges; ++i)
        sg.emplace_back(i);
    Archive fruit, whole, cut;
    for (int k = 0; k < wedges; k++) {
        fruit.add(sg[k], k, 0, sg[k].volume);
        for (int i = 0; i < int(sg[k].cells.size()); i++)
            whole.add(sg[k], k, i, sg[k].cells[i]);
    }
    fruit.save(out / "segments.cell");
    whole.save(out / "whole.cell");
    std::cout << "segment,whole,slab,top,bottom\n";
    for (int k = 0; k < wedges; k++) {
        auto &s = sg[k];
        int n = 0, hit = 0, far = 0, total = 0;
        for (int i = 0; i < int(s.cells.size()); i++) {
            auto &c = s.cells[i];
            if (c.empty())
                continue;
            total++;
            clip(c, {0, 0, 1}, front / s.sz, -5);
            clip(c, {0, 0, -1}, -back / s.sz, -6);
            if (c.empty())
                continue;
            n++;
            for (auto &f : c) {
                if (f.plane == -5)
                    hit++;
                if (f.plane == -6)
                    far++;
            }
            cut.add(s, k, i, c);
        }
        std::cout << k << ',' << total << ',' << n << ',' << hit << ',' << far << "\n";
    }
    cut.save(out / "slab.cell");
}
