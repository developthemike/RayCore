// Binary FBX reader (see fbx.h). The format: a header, then a tree of nodes, each with a name, a
// list of typed properties (numbers, strings, and arrays that may be zlib-compressed) and child
// nodes. Objects (meshes, models, materials) are linked by "Connections" between their ids.

#include "fbx.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <unordered_map>

namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("FBX: " + what); }

// ---------------------------------------------------------------------------------------------
// zlib / DEFLATE decompression (RFC 1950 and 1951), enough for FBX's compressed arrays
// ---------------------------------------------------------------------------------------------
class Inflater {
public:
    Inflater(const uint8_t* in, size_t size, uint8_t* out, size_t outSize)
        : in_(in), size_(size), out_(out), outSize_(outSize) {}

    void run() {
        if (size_ < 2 || (in_[0] & 0x0F) != 8 || ((in_[0] << 8) | in_[1]) % 31 != 0)
            fail("compressed array is not zlib data");
        pos_ = 2;  // the zlib header; the Adler-32 checksum at the end is not checked
        int last;
        do {
            last = bits(1);
            const int type = bits(2);
            if (type == 0) stored();
            else if (type == 1) fixed();
            else if (type == 2) dynamic();
            else fail("invalid compressed block");
        } while (!last);
        if (outPos_ != outSize_) fail("compressed array has the wrong length");
    }

private:
    struct Huffman {
        short count[16];   // codes of each length
        short symbol[320]; // symbols ordered by code
    };

    int bits(int n) {
        while (bitCount_ < n) {
            if (pos_ >= size_) fail("compressed array ends early");
            bitBuf_ |= (uint32_t)in_[pos_++] << bitCount_;
            bitCount_ += 8;
        }
        const int v = (int)(bitBuf_ & ((1u << n) - 1u));
        bitBuf_ >>= n;
        bitCount_ -= n;
        return v;
    }

    void put(uint8_t b) {
        if (outPos_ >= outSize_) fail("compressed array is longer than declared");
        out_[outPos_++] = b;
    }

    static void build(Huffman& h, const short* lengths, int n) {
        std::memset(h.count, 0, sizeof(h.count));
        for (int s = 0; s < n; ++s) h.count[lengths[s]]++;
        short offset[16];
        offset[1] = 0;
        for (int len = 1; len < 15; ++len) offset[len + 1] = (short)(offset[len] + h.count[len]);
        for (int s = 0; s < n; ++s)
            if (lengths[s] != 0) h.symbol[offset[lengths[s]]++] = (short)s;
    }

    int decode(const Huffman& h) {
        int code = 0, first = 0, index = 0;
        for (int len = 1; len <= 15; ++len) {
            code |= bits(1);
            const int count = h.count[len];
            if (code - count < first) return h.symbol[index + (code - first)];
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        fail("invalid Huffman code");
    }

    void stored() {
        bitBuf_ = 0;  // skip to the byte boundary
        bitCount_ = 0;
        if (pos_ + 4 > size_) fail("compressed array ends early");
        const unsigned len = in_[pos_] | (in_[pos_ + 1] << 8);
        const unsigned nlen = in_[pos_ + 2] | (in_[pos_ + 3] << 8);
        if (len != (~nlen & 0xFFFFu)) fail("invalid stored block");
        pos_ += 4;
        if (pos_ + len > size_) fail("compressed array ends early");
        for (unsigned i = 0; i < len; ++i) put(in_[pos_ + i]);
        pos_ += len;
    }

    void codes(const Huffman& lit, const Huffman& dist) {
        static const short lbase[29] = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                                        31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
        static const short lext[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                       2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
        static const short dbase[30] = {1,   2,   3,   4,   5,   7,    9,    13,   17,   25,
                                        33,  49,  65,  97,  129, 193,  257,  385,  513,  769,
                                        1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
        static const short dext[30] = {0, 0, 0, 0, 1, 1, 2, 2,  3,  3,  4,  4,  5,  5,  6,
                                       6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
        for (;;) {
            int sym = decode(lit);
            if (sym < 256) {
                put((uint8_t)sym);
            } else if (sym == 256) {
                return;
            } else {
                sym -= 257;
                if (sym >= 29) fail("invalid length code");
                const int len = lbase[sym] + bits(lext[sym]);
                const int ds = decode(dist);
                if (ds >= 30) fail("invalid distance code");
                const size_t d = (size_t)(dbase[ds] + bits(dext[ds]));
                if (d > outPos_) fail("distance too far back");
                for (int i = 0; i < len; ++i) put(out_[outPos_ - d]);
            }
        }
    }

    void fixed() {
        short lengths[288 + 30];
        int s = 0;
        for (; s < 144; ++s) lengths[s] = 8;
        for (; s < 256; ++s) lengths[s] = 9;
        for (; s < 280; ++s) lengths[s] = 7;
        for (; s < 288; ++s) lengths[s] = 8;
        Huffman lit, dist;
        build(lit, lengths, 288);
        for (s = 0; s < 30; ++s) lengths[s] = 5;
        build(dist, lengths, 30);
        codes(lit, dist);
    }

    void dynamic() {
        static const short order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
        const int nlen = bits(5) + 257, ndist = bits(5) + 1, ncode = bits(4) + 4;
        if (nlen > 286 || ndist > 30) fail("invalid compressed block header");
        short lengths[320] = {};
        for (int i = 0; i < ncode; ++i) lengths[order[i]] = (short)bits(3);
        Huffman lencode;
        build(lencode, lengths, 19);
        int index = 0;
        while (index < nlen + ndist) {
            int sym = decode(lencode);
            if (sym < 16) {
                lengths[index++] = (short)sym;
                continue;
            }
            short len = 0;
            int repeat;
            if (sym == 16) {
                if (index == 0) fail("invalid code lengths");
                len = lengths[index - 1];
                repeat = 3 + bits(2);
            } else if (sym == 17) {
                repeat = 3 + bits(3);
            } else {
                repeat = 11 + bits(7);
            }
            if (index + repeat > nlen + ndist) fail("invalid code lengths");
            while (repeat--) lengths[index++] = len;
        }
        Huffman lit, dist;
        build(lit, lengths, nlen);
        build(dist, lengths + nlen, ndist);
        codes(lit, dist);
    }

    const uint8_t* in_;
    size_t size_, pos_ = 0;
    uint8_t* out_;
    size_t outSize_, outPos_ = 0;
    uint32_t bitBuf_ = 0;
    int bitCount_ = 0;
};

// ---------------------------------------------------------------------------------------------
// Node tree
// ---------------------------------------------------------------------------------------------
struct Property {
    char type = 0;
    double number = 0.0;          // scalar numbers and booleans
    int64_t integer = 0;          // scalar integers (exact; ids are 64-bit)
    std::string string;           // 'S' (and 'R', raw bytes)
    std::vector<double> numbers;  // arrays of any number type
    std::vector<int64_t> ints;    // integer arrays ('i', 'l'), exact
};

struct Node {
    std::string name;
    std::vector<Property> props;
    std::vector<Node> children;

    const Node* child(const char* n) const {
        for (const Node& c : children)
            if (c.name == n) return &c;
        return nullptr;
    }
};

class Parser {
public:
    explicit Parser(const std::vector<uint8_t>& data) : d_(data) {}

    Node parse() {
        static const char kMagic[] = "Kaydara FBX Binary  ";
        if (d_.size() < 27 || std::memcmp(d_.data(), kMagic, 20) != 0) {
            if (d_.size() >= 5 && std::memcmp(d_.data(), "; FBX", 5) == 0)
                fail("ASCII FBX files are not supported; export as binary FBX");
            fail("not a binary FBX file");
        }
        version_ = (uint32_t)u32(23);
        if (version_ < 7000) fail("FBX version " + std::to_string(version_) + " is too old (7.0 or newer needed)");
        wide_ = version_ >= 7500;
        Node root;
        size_t p = 27;
        for (;;) {
            Node n;
            if (!node(p, n)) break;
            root.children.push_back(std::move(n));
        }
        return root;
    }

private:
    uint64_t u32(size_t p) const {
        need(p, 4);
        return (uint64_t)d_[p] | ((uint64_t)d_[p + 1] << 8) | ((uint64_t)d_[p + 2] << 16) | ((uint64_t)d_[p + 3] << 24);
    }
    uint64_t u64(size_t p) const { return u32(p) | (u32(p + 4) << 32); }
    uint64_t word(size_t p) const { return wide_ ? u64(p) : u32(p); }
    void need(size_t p, size_t n) const {
        if (p > d_.size() || n > d_.size() - p) fail("file is truncated or damaged");
    }
    template <typename T>
    T read(size_t p) const {
        need(p, sizeof(T));
        T v;
        std::memcpy(&v, d_.data() + p, sizeof(T));
        return v;
    }

    // Reads the node at p into n and moves p past it; false at the end-of-list marker.
    bool node(size_t& p, Node& n, int depth = 0) {
        if (depth > 64) fail("nodes nested too deeply");
        const int w = wide_ ? 8 : 4;
        const uint64_t end = word(p), numProps = word(p + w);
        need(p + 3 * w, 1);
        const size_t nameLen = d_[p + 3 * w];
        if (end == 0) {  // null record: end of a node list
            p += 3 * w + 1;
            return false;
        }
        if (end <= p || end > d_.size()) fail("file is truncated or damaged");
        size_t q = p + 3 * w + 1;
        need(q, nameLen);
        n.name.assign(reinterpret_cast<const char*>(d_.data() + q), nameLen);
        q += nameLen;
        n.props.resize((size_t)numProps);
        for (Property& prop : n.props) property(q, prop);
        while (q < end) {
            Node c;
            if (!node(q, c, depth + 1)) break;
            n.children.push_back(std::move(c));
        }
        p = (size_t)end;
        return true;
    }

    void property(size_t& q, Property& prop) {
        need(q, 1);
        prop.type = (char)d_[q++];
        switch (prop.type) {
            case 'Y': prop.integer = read<int16_t>(q); q += 2; break;
            case 'C': need(q, 1); prop.integer = d_[q] != 0; q += 1; break;
            case 'I': prop.integer = read<int32_t>(q); q += 4; break;
            case 'L': prop.integer = read<int64_t>(q); q += 8; break;
            case 'F': prop.number = read<float>(q); q += 4; return;
            case 'D': prop.number = read<double>(q); q += 8; return;
            case 'S':
            case 'R': {
                const size_t len = (size_t)u32(q);
                need(q + 4, len);
                prop.string.assign(reinterpret_cast<const char*>(d_.data() + q + 4), len);
                q += 4 + len;
                return;
            }
            case 'f': case 'd': case 'i': case 'l': case 'b': array(q, prop); return;
            default: fail(std::string("unknown property type '") + prop.type + "'");
        }
        prop.number = (double)prop.integer;
    }

    void array(size_t& q, Property& prop) {
        const size_t count = (size_t)u32(q), encoding = (size_t)u32(q + 4), bytes = (size_t)u32(q + 8);
        q += 12;
        need(q, bytes);
        const size_t elem = prop.type == 'd' || prop.type == 'l' ? 8 : prop.type == 'b' ? 1 : 4;
        if (count > (size_t(1) << 31) / elem) fail("array too large");
        std::vector<uint8_t> raw(count * elem);
        if (encoding == 0) {
            if (bytes != raw.size()) fail("array has the wrong length");
            if (!raw.empty()) std::memcpy(raw.data(), d_.data() + q, bytes);
        } else if (encoding == 1) {
            Inflater(d_.data() + q, bytes, raw.data(), raw.size()).run();
        } else {
            fail("unknown array encoding");
        }
        q += bytes;
        auto at = [&](size_t i, auto zero) {
            decltype(zero) v;
            std::memcpy(&v, raw.data() + i * sizeof(v), sizeof(v));
            return v;
        };
        if (prop.type == 'i' || prop.type == 'l') {
            prop.ints.resize(count);
            for (size_t i = 0; i < count; ++i)
                prop.ints[i] = prop.type == 'i' ? (int64_t)at(i, int32_t()) : at(i, int64_t());
        } else {
            prop.numbers.resize(count);
            for (size_t i = 0; i < count; ++i)
                prop.numbers[i] = prop.type == 'd' ? at(i, double()) : prop.type == 'f' ? (double)at(i, float())
                                                                                       : (double)raw[i];
        }
    }

    const std::vector<uint8_t>& d_;
    uint32_t version_ = 0;
    bool wide_ = false;
};

// ---------------------------------------------------------------------------------------------
// Transforms
// ---------------------------------------------------------------------------------------------
struct Mat4 {
    double m[4][4];
    static Mat4 identity() {
        Mat4 r{};
        for (int i = 0; i < 4; ++i) r.m[i][i] = 1.0;
        return r;
    }
    static Mat4 translate(const double t[3]) {
        Mat4 r = identity();
        for (int i = 0; i < 3; ++i) r.m[i][3] = t[i];
        return r;
    }
    static Mat4 scale(const double s[3]) {
        Mat4 r = identity();
        for (int i = 0; i < 3; ++i) r.m[i][i] = s[i];
        return r;
    }
    static Mat4 rotateAxis(int axis, double deg) {
        Mat4 r = identity();
        const double a = deg * 3.14159265358979323846 / 180.0, c = std::cos(a), s = std::sin(a);
        const int i = (axis + 1) % 3, j = (axis + 2) % 3;
        r.m[i][i] = c;
        r.m[i][j] = -s;
        r.m[j][i] = s;
        r.m[j][j] = c;
        return r;
    }
    // Euler angles in degrees; FBX rotation orders 0..5 = XYZ, XZY, YZX, YXZ, ZXY, ZYX, the axis
    // listed first applied first.
    static Mat4 euler(const double deg[3], int order) {
        static const int axes[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 2, 0}, {1, 0, 2}, {2, 0, 1}, {2, 1, 0}};
        const int* a = axes[(order >= 0 && order < 6) ? order : 0];
        return rotateAxis(a[2], deg[a[2]]) * rotateAxis(a[1], deg[a[1]]) * rotateAxis(a[0], deg[a[0]]);
    }
    Mat4 operator*(const Mat4& b) const {
        Mat4 r{};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                for (int k = 0; k < 4; ++k) r.m[i][j] += m[i][k] * b.m[k][j];
        return r;
    }
    vec3 point(const double p[3]) const {
        double r[3];
        for (int i = 0; i < 3; ++i) r[i] = m[i][0] * p[0] + m[i][1] * p[1] + m[i][2] * p[2] + m[i][3];
        return vec3((float)r[0], (float)r[1], (float)r[2]);
    }
    // Inverse of an affine transform (the upper 3x3 must be invertible).
    Mat4 inverseAffine() const {
        const double(*a)[4] = m;
        const double det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) -
                           a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
                           a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
        Mat4 r = identity();
        if (std::fabs(det) < 1e-300) return r;
        const double id = 1.0 / det;
        r.m[0][0] = (a[1][1] * a[2][2] - a[1][2] * a[2][1]) * id;
        r.m[0][1] = (a[0][2] * a[2][1] - a[0][1] * a[2][2]) * id;
        r.m[0][2] = (a[0][1] * a[1][2] - a[0][2] * a[1][1]) * id;
        r.m[1][0] = (a[1][2] * a[2][0] - a[1][0] * a[2][2]) * id;
        r.m[1][1] = (a[0][0] * a[2][2] - a[0][2] * a[2][0]) * id;
        r.m[1][2] = (a[0][2] * a[1][0] - a[0][0] * a[1][2]) * id;
        r.m[2][0] = (a[1][0] * a[2][1] - a[1][1] * a[2][0]) * id;
        r.m[2][1] = (a[0][1] * a[2][0] - a[0][0] * a[2][1]) * id;
        r.m[2][2] = (a[0][0] * a[1][1] - a[0][1] * a[1][0]) * id;
        for (int i = 0; i < 3; ++i)
            r.m[i][3] = -(r.m[i][0] * a[0][3] + r.m[i][1] * a[1][3] + r.m[i][2] * a[2][3]);
        return r;
    }
};

// ---------------------------------------------------------------------------------------------
// Scene assembly
// ---------------------------------------------------------------------------------------------

// An object's name without the "\0\1Class" suffix FBX appends.
std::string objectName(const Node& obj) {
    if (obj.props.size() < 2) return std::string();
    const std::string& s = obj.props[1].string;
    const size_t cut = s.find(std::string("\0\x01", 2));
    return cut == std::string::npos ? s : s.substr(0, cut);
}

// A value from an object's Properties70 block: P: "name", "type", "label", "flags", values...
bool prop70(const Node& obj, const char* name, double* out, int n) {
    const Node* block = obj.child("Properties70");
    if (!block) return false;
    for (const Node& p : block->children) {
        if (p.name != "P" || p.props.empty() || p.props[0].string != name) continue;
        if ((int)p.props.size() < 4 + n) return false;
        for (int i = 0; i < n; ++i) out[i] = p.props[4 + i].number;
        return true;
    }
    return false;
}

double prop70Or(const Node& obj, const char* name, double fallback) {
    double v;
    return prop70(obj, name, &v, 1) ? v : fallback;
}

const Property* childArray(const Node& n, const char* name) {
    const Node* c = n.child(name);
    return c && !c->props.empty() ? &c->props[0] : nullptr;
}

std::string childString(const Node& n, const char* name) {
    const Node* c = n.child(name);
    return c && !c->props.empty() ? c->props[0].string : std::string();
}

// Local transform of a model (FBX SDK convention):
// T * Roff * Rp * Rpre * R * Rpost^-1 * Rp^-1 * Soff * Sp * S * Sp^-1
Mat4 localTransform(const Node& model) {
    double t[3] = {0, 0, 0}, r[3] = {0, 0, 0}, s[3] = {1, 1, 1};
    double pre[3] = {0, 0, 0}, post[3] = {0, 0, 0};
    double roff[3] = {0, 0, 0}, rp[3] = {0, 0, 0}, soff[3] = {0, 0, 0}, sp[3] = {0, 0, 0};
    prop70(model, "Lcl Translation", t, 3);
    prop70(model, "Lcl Rotation", r, 3);
    prop70(model, "Lcl Scaling", s, 3);
    prop70(model, "PreRotation", pre, 3);
    prop70(model, "PostRotation", post, 3);
    prop70(model, "RotationOffset", roff, 3);
    prop70(model, "RotationPivot", rp, 3);
    prop70(model, "ScalingOffset", soff, 3);
    prop70(model, "ScalingPivot", sp, 3);
    const int order = (int)prop70Or(model, "RotationOrder", 0.0);
    const double nrp[3] = {-rp[0], -rp[1], -rp[2]}, nsp[3] = {-sp[0], -sp[1], -sp[2]};
    return Mat4::translate(t) * Mat4::translate(roff) * Mat4::translate(rp) * Mat4::euler(pre, 0) *
           Mat4::euler(r, order) * Mat4::euler(post, 0).inverseAffine() * Mat4::translate(nrp) *
           Mat4::translate(soff) * Mat4::translate(sp) * Mat4::scale(s) * Mat4::translate(nsp);
}

// Transform applied to a model's geometry only (not inherited by its children).
Mat4 geometricTransform(const Node& model) {
    double t[3] = {0, 0, 0}, r[3] = {0, 0, 0}, s[3] = {1, 1, 1};
    prop70(model, "GeometricTranslation", t, 3);
    prop70(model, "GeometricRotation", r, 3);
    prop70(model, "GeometricScaling", s, 3);
    return Mat4::translate(t) * Mat4::euler(r, 0) * Mat4::scale(s);
}

// Which value of a layer element (normals, materials) belongs to polygon-vertex pv of polygon
// 'poly', whose control point is cp. Returns -1 if there is none.
struct LayerMap {
    enum Mode { None, ByPolygonVertex, ByVertex, ByPolygon, AllSame } mode = None;
    const std::vector<int64_t>* index = nullptr;  // IndexToDirect
    size_t count = 0;                             // number of direct values

    void init(const Node& layer, size_t values) {
        const std::string m = childString(layer, "MappingInformationType");
        if (m == "ByPolygonVertex") mode = ByPolygonVertex;
        else if (m == "ByVertice" || m == "ByVertex" || m == "ByControlPoint") mode = ByVertex;
        else if (m == "ByPolygon") mode = ByPolygon;
        else if (m == "AllSame") mode = AllSame;
        count = values;
    }
    long long lookup(size_t pv, size_t cp, size_t poly) const {
        size_t i;
        switch (mode) {
            case ByPolygonVertex: i = pv; break;
            case ByVertex: i = cp; break;
            case ByPolygon: i = poly; break;
            case AllSame: i = 0; break;
            default: return -1;
        }
        if (index) {
            if (i >= index->size()) return -1;
            const int64_t j = (*index)[i];
            return j >= 0 && (size_t)j < count ? j : -1;
        }
        return i < count ? (long long)i : -1;
    }
};

}  // namespace

FbxScene loadFbx(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) fail("cannot open " + path);
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const Node root = Parser(data).parse();
    data.clear();
    data.shrink_to_fit();

    // Axis system and units: convert to y up, x right, z towards the viewer, in metres.
    double axis[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};  // rows: new x, y, z in file coordinates
    double metres = 0.01;                                    // FBX units are centimetres by default
    if (const Node* gs = root.child("GlobalSettings")) {
        const int up = (int)prop70Or(*gs, "UpAxis", 1), upSign = (int)prop70Or(*gs, "UpAxisSign", 1);
        const int front = (int)prop70Or(*gs, "FrontAxis", 2), frontSign = (int)prop70Or(*gs, "FrontAxisSign", 1);
        const int coord = (int)prop70Or(*gs, "CoordAxis", 0), coordSign = (int)prop70Or(*gs, "CoordAxisSign", 1);
        if (up >= 0 && up < 3 && front >= 0 && front < 3 && coord >= 0 && coord < 3 && up != front &&
            up != coord && front != coord) {
            std::memset(axis, 0, sizeof(axis));
            axis[0][coord] = coordSign < 0 ? -1.0 : 1.0;
            axis[1][up] = upSign < 0 ? -1.0 : 1.0;
            axis[2][front] = frontSign < 0 ? -1.0 : 1.0;
        }
        metres = prop70Or(*gs, "UnitScaleFactor", 1.0) * 0.01;
    }
    Mat4 toScene = Mat4::identity();
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) toScene.m[i][j] = axis[i][j] * metres;

    // Objects by id.
    std::unordered_map<int64_t, const Node*> geometries, models, materials;
    if (const Node* objects = root.child("Objects")) {
        for (const Node& o : objects->children) {
            if (o.props.empty()) continue;
            const int64_t id = o.props[0].integer;
            if (o.name == "Geometry" && o.props.size() >= 3 && o.props[2].string == "Mesh") geometries[id] = &o;
            else if (o.name == "Model") models[id] = &o;
            else if (o.name == "Material") materials[id] = &o;
        }
    }
    if (geometries.empty()) fail("the file contains no meshes");

    // Object-object connections: geometry -> model, material -> model (in order), model -> parent.
    std::unordered_map<int64_t, int64_t> parent;
    std::unordered_map<int64_t, std::vector<int64_t>> modelGeometries, modelMaterials;
    if (const Node* conns = root.child("Connections")) {
        for (const Node& c : conns->children) {
            if (c.name != "C" || c.props.size() < 3 || c.props[0].string != "OO") continue;
            const int64_t child = c.props[1].integer, par = c.props[2].integer;
            if (geometries.count(child) && models.count(par)) modelGeometries[par].push_back(child);
            else if (materials.count(child) && models.count(par)) modelMaterials[par].push_back(child);
            else if (models.count(child)) parent[child] = par;
        }
    }

    // Materials, in the order of their ids' first use.
    FbxScene out;
    std::map<int64_t, int> materialIndex;
    auto materialOf = [&](int64_t id) {
        auto it = materialIndex.find(id);
        if (it != materialIndex.end()) return it->second;
        const Node& m = *materials[id];
        FbxMaterial fm;
        fm.name = objectName(m);
        double c[3];
        if (prop70(m, "DiffuseColor", c, 3) || prop70(m, "Diffuse", c, 3))
            fm.diffuse = vec3((float)c[0], (float)c[1], (float)c[2]);
        fm.diffuse *= (float)prop70Or(m, "DiffuseFactor", 1.0);
        if (prop70(m, "SpecularColor", c, 3) || prop70(m, "Specular", c, 3))
            fm.specular = vec3((float)c[0], (float)c[1], (float)c[2]) * (float)prop70Or(m, "SpecularFactor", 1.0);
        fm.shininess = (float)prop70Or(m, "ShininessExponent", prop70Or(m, "Shininess", 0.0));
        if (prop70(m, "EmissiveColor", c, 3) || prop70(m, "Emissive", c, 3))
            fm.emissive = vec3((float)c[0], (float)c[1], (float)c[2]) * (float)prop70Or(m, "EmissiveFactor", 1.0);
        double opacity;
        if (prop70(m, "Opacity", &opacity, 1)) fm.opacity = (float)opacity;
        else fm.opacity = 1.0f - (float)prop70Or(m, "TransparencyFactor", 0.0);
        const int index = (int)out.materials.size();
        out.materials.push_back(fm);
        materialIndex[id] = index;
        return index;
    };

    auto worldTransform = [&](int64_t id) {
        Mat4 m = Mat4::identity();
        for (int guard = 0; guard < 256 && models.count(id); ++guard) {
            m = localTransform(*models[id]) * m;
            auto p = parent.find(id);
            if (p == parent.end()) break;
            id = p->second;
        }
        return m;
    };

    for (const auto& entry : modelGeometries) {
        const int64_t modelId = entry.first;
        const Node& model = *models[modelId];
        const Mat4 M = toScene * worldTransform(modelId) * geometricTransform(model);
        const Mat4 Minv = M.inverseAffine();
        const double det = M.m[0][0] * (M.m[1][1] * M.m[2][2] - M.m[1][2] * M.m[2][1]) -
                           M.m[0][1] * (M.m[1][0] * M.m[2][2] - M.m[1][2] * M.m[2][0]) +
                           M.m[0][2] * (M.m[1][0] * M.m[2][1] - M.m[1][1] * M.m[2][0]);
        std::vector<int> mats;
        for (int64_t id : modelMaterials[modelId]) mats.push_back(materialOf(id));

        for (int64_t geomId : entry.second) {
            const Node& g = *geometries[geomId];
            const Property* verts = childArray(g, "Vertices");
            const Property* polys = childArray(g, "PolygonVertexIndex");
            if (!verts || !polys) continue;
            const std::vector<double>& V = verts->numbers;
            const std::vector<int64_t>& PV = polys->ints;
            const size_t numVerts = V.size() / 3;

            const Property* normalsProp = nullptr;
            LayerMap normalMap;
            if (const Node* ln = g.child("LayerElementNormal")) {
                normalsProp = childArray(*ln, "Normals");
                if (normalsProp) {
                    normalMap.init(*ln, normalsProp->numbers.size() / 3);
                    if (childString(*ln, "ReferenceInformationType") == "IndexToDirect")
                        if (const Property* ni = childArray(*ln, "NormalsIndex")) normalMap.index = &ni->ints;
                }
            }
            const Property* matProp = nullptr;
            LayerMap matMap;
            if (const Node* lm = g.child("LayerElementMaterial")) {
                matProp = childArray(*lm, "Materials");
                if (matProp) matMap.init(*lm, matProp->ints.size());
            }

            const int meshIndex = (int)out.meshNames.size();
            out.meshNames.push_back(objectName(model));

            // Polygons: a negative index (stored as ~index) ends each polygon.
            std::vector<size_t> corner;  // polygon-vertex indices of the current polygon
            size_t poly = 0;
            for (size_t pv = 0; pv < PV.size(); ++pv) {
                corner.push_back(pv);
                if (PV[pv] >= 0) continue;
                // Fan triangulation (exact for the convex polygons modelling tools export).
                long long m = -1;
                if (matProp) {
                    const long long k = matMap.lookup(corner[0], 0, poly);
                    if (k >= 0) {
                        const int64_t local = matProp->ints[(size_t)k];
                        m = local >= 0 && (size_t)local < mats.size() ? mats[(size_t)local] : -1;
                    }
                } else if (!mats.empty()) {
                    m = mats[0];
                }
                for (size_t k = 1; k + 1 < corner.size(); ++k) {
                    const size_t tri[3] = {corner[0], corner[k], corner[k + 1]};
                    vec3 p[3], n[3];
                    bool ok = true;
                    for (int c = 0; c < 3 && ok; ++c) {
                        const int64_t raw = PV[tri[c]];
                        const size_t cp = (size_t)(raw < 0 ? ~raw : raw);
                        if (cp >= numVerts) { ok = false; break; }
                        p[c] = M.point(&V[3 * cp]);
                        n[c] = vec3(0.0f);
                        if (normalsProp) {
                            const long long ni = normalMap.lookup(tri[c], cp, poly);
                            if (ni >= 0) {
                                const double* nv = &normalsProp->numbers[3 * (size_t)ni];
                                // Normals transform by the inverse transpose.
                                double r[3];
                                for (int i = 0; i < 3; ++i)
                                    r[i] = Minv.m[0][i] * nv[0] + Minv.m[1][i] * nv[1] + Minv.m[2][i] * nv[2];
                                n[c] = vec3((float)r[0], (float)r[1], (float)r[2]);
                            }
                        }
                    }
                    if (!ok) continue;
                    if (det < 0.0) std::swap(p[1], p[2]), std::swap(n[1], n[2]);  // mirrored: keep winding
                    const vec3 fn = cross(p[1] - p[0], p[2] - p[0]);
                    if (!(dot(fn, fn) > 0.0f)) continue;  // degenerate
                    for (int c = 0; c < 3; ++c) {
                        const float l2 = dot(n[c], n[c]);
                        n[c] = l2 > 0.0f ? n[c] * (1.0f / std::sqrt(l2)) : normalize(fn);
                        out.positions.push_back(p[c]);
                        out.normals.push_back(n[c]);
                    }
                    out.material.push_back((int)m);
                    out.meshOf.push_back(meshIndex);
                }
                corner.clear();
                ++poly;
            }
        }
    }
    if (out.material.empty()) fail("the meshes contain no triangles");
    return out;
}
