/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_CONV_COORD_HPP
#define CATLASS_CONV_COORD_HPP

#include "catlass/coord.hpp"

namespace Catlass {

/// Computes the conv output size along one axis:
/// (inSize + totalPad - dilation * (kernel - 1) - 1) / stride + 1.
/// The intermediate arithmetic is done in int64_t to avoid uint32_t underflow when the padded
/// input is smaller than the dilated kernel. Returns 0 (no valid output position) in that case
/// or when stride is 0.
CATLASS_HOST_DEVICE
constexpr int64_t ConvOutputSize(int64_t inSize, int64_t totalPad, int64_t kernel, int64_t stride, int64_t dilation)
{
    int64_t numerator = inSize + totalPad - dilation * (kernel - 1) - 1;
    if (numerator < 0 || stride <= 0) {
        return 0;
    }
    return numerator / stride + 1;
}

/// Shape of conv3d operation
struct Conv3dParams {
public:
    typedef uint32_t Index;
    static constexpr uint32_t N0 = 16;
    using Fmap6HDShape = Coord<6, Index>;       // {batch, di, cin1, hi, wi, cin0}
    using FilterFracZ3DShape = Coord<7, Index>; // {kd, cin1, kh, kw, n1, n0, cin0}
    using Out6HDShape = Coord<6, Index>;        // {batch, do, cout1, ho, wo, cout0}
    using Strides = Coord<3, Index>;
    using Pads = Coord<3, Index>;
    using Dilations = Coord<3, Index>;

private:
    Fmap6HDShape fmap6HDShape_;
    FilterFracZ3DShape filterFracZ3DShape_;
    Out6HDShape out6HDShape_;
    Strides strides_;
    Pads pads_;
    Dilations dilations_;
    Index cout_;

public:
    CATLASS_HOST_DEVICE
    Conv3dParams(
        Index BATCH = 1, Index Di = 1, Index Cin1 = 1, Index Hi = 1, Index Wi = 1, Index C0 = 16, Index Kd = 1,
        Index Kh = 1, Index Kw = 1, Index N1 = 1, Index Do = 1, Index Ho = 1, Index Wo = 1, Index Cout1 = 1,
        Index Cout = 1, Index padHead = 0, Index padTop = 0, Index padLeft = 0, Index strideD = 1, Index strideH = 1,
        Index strideW = 1, Index dilationD = 1, Index dilationH = 1, Index dilationW = 1)
        : fmap6HDShape_(MakeCoord(BATCH, Di, Cin1, Hi, Wi, C0)),
          filterFracZ3DShape_(MakeCoord(Kd, Cin1, Kh, Kw, N1, N0, C0)),
          out6HDShape_(MakeCoord(BATCH, Do, Cout1, Ho, Wo, C0)),
          cout_(Cout),
          pads_(MakeCoord(padHead, padTop, padLeft)),
          strides_(MakeCoord(strideD, strideH, strideW)),
          dilations_(MakeCoord(dilationD, dilationH, dilationW))
    {}

    CATLASS_HOST_DEVICE
    static Conv3dParams MakeConvCoord(
        const uint32_t* fmapShape, const uint32_t* filterShape, const uint32_t* paddings, const uint32_t* strides,
        const uint32_t* dilations)
    {
        return Conv3dParams(
            fmapShape[0], fmapShape[1], fmapShape[2], fmapShape[3], fmapShape[4], fmapShape[5], filterShape[0],
            filterShape[1], filterShape[2], CeilDiv(filterShape[3], N0),
            static_cast<Index>(
                ConvOutputSize(fmapShape[1], paddings[0] * 2, filterShape[0], strides[0], dilations[0])), // Do
            static_cast<Index>(
                ConvOutputSize(fmapShape[3], paddings[1] * 2, filterShape[1], strides[1], dilations[1])), // Ho
            static_cast<Index>(
                ConvOutputSize(fmapShape[4], paddings[2] * 2, filterShape[2], strides[2], dilations[2])), // Wo
            CeilDiv(filterShape[3], fmapShape[5]), filterShape[3], paddings[0], paddings[1], paddings[2], strides[0],
            strides[1], strides[2], dilations[0], dilations[1], dilations[2]);
    }

    // fmapShape
    CATLASS_HOST_DEVICE
    Index const& batch() const
    {
        return fmap6HDShape_[0];
    }
    CATLASS_HOST_DEVICE
    Index const& cin1() const
    {
        return fmap6HDShape_[2];
    }
    CATLASS_HOST_DEVICE
    Index const& di() const
    {
        return fmap6HDShape_[1];
    }
    CATLASS_HOST_DEVICE
    Index const& hi() const
    {
        return fmap6HDShape_[3];
    }
    CATLASS_HOST_DEVICE
    Index const& wi() const
    {
        return fmap6HDShape_[4];
    }
    CATLASS_HOST_DEVICE
    Index const& cin0() const
    {
        return fmap6HDShape_[5];
    }
    CATLASS_HOST_DEVICE
    Index const hiwi() const
    {
        return fmap6HDShape_[3] * fmap6HDShape_[4];
    }

    // filterShape
    CATLASS_HOST_DEVICE
    Index const& kd() const
    {
        return filterFracZ3DShape_[0];
    }
    CATLASS_HOST_DEVICE
    Index const& kh() const
    {
        return filterFracZ3DShape_[2];
    }
    CATLASS_HOST_DEVICE
    Index const& kw() const
    {
        return filterFracZ3DShape_[3];
    }
    CATLASS_HOST_DEVICE
    Index const khkw() const
    {
        return filterFracZ3DShape_[2] * filterFracZ3DShape_[3];
    }
    CATLASS_HOST_DEVICE
    Index const kdc1khkw() const
    {
        return filterFracZ3DShape_[0] * filterFracZ3DShape_[1] * filterFracZ3DShape_[2] * filterFracZ3DShape_[3];
    }
    CATLASS_HOST_DEVICE
    Index const& n1() const
    {
        return filterFracZ3DShape_[4];
    }
    CATLASS_HOST_DEVICE
    Index const& n0() const
    {
        return filterFracZ3DShape_[5];
    }

    // outShape
    CATLASS_HOST_DEVICE
    Index const& dout() const
    {
        return out6HDShape_[1];
    }
    CATLASS_HOST_DEVICE
    Index const& ho() const
    {
        return out6HDShape_[3];
    }
    CATLASS_HOST_DEVICE
    Index const& wo() const
    {
        return out6HDShape_[4];
    }
    CATLASS_HOST_DEVICE
    Index const& cout1() const
    {
        return out6HDShape_[2];
    }
    CATLASS_HOST_DEVICE
    Index const& cout0() const
    {
        return out6HDShape_[5];
    }
    CATLASS_HOST_DEVICE
    Index const& cout() const
    {
        return cout_;
    }

    /// paddings
    CATLASS_HOST_DEVICE
    Index const& padhead() const
    {
        return pads_[0];
    }
    CATLASS_HOST_DEVICE
    Index const& padtail() const
    {
        return pads_[0];
    }
    CATLASS_HOST_DEVICE
    Index const& padtop() const
    {
        return pads_[1];
    }
    CATLASS_HOST_DEVICE
    Index const& padbottom() const
    {
        return pads_[1];
    }
    CATLASS_HOST_DEVICE
    Index const& padleft() const
    {
        return pads_[2];
    }
    CATLASS_HOST_DEVICE
    Index const& padright() const
    {
        return pads_[2];
    }

    /// strideSize
    CATLASS_HOST_DEVICE
    Index const& sD() const
    {
        return strides_[0];
    }
    CATLASS_HOST_DEVICE
    Index const& sH() const
    {
        return strides_[1];
    }
    CATLASS_HOST_DEVICE
    Index const& sW() const
    {
        return strides_[2];
    }

    /// dilationSize
    CATLASS_HOST_DEVICE
    Index const& dD() const
    {
        return dilations_[0];
    }
    CATLASS_HOST_DEVICE
    Index const dilatedKernelD() const
    {
        return 1 + (filterFracZ3DShape_[0] - 1) * dilations_[0];
    }
    CATLASS_HOST_DEVICE
    Index const& dH() const
    {
        return dilations_[1];
    }
    CATLASS_HOST_DEVICE
    Index const dilatedKernelH() const
    {
        return 1 + (filterFracZ3DShape_[2] - 1) * dilations_[1];
    }
    CATLASS_HOST_DEVICE
    Index const& dW() const
    {
        return dilations_[2];
    }
    CATLASS_HOST_DEVICE
    Index const dilatedKernelW() const
    {
        return 1 + (filterFracZ3DShape_[3] - 1) * dilations_[2];
    }

    ///// used in block
    CATLASS_HOST_DEVICE
    Index const howo() const
    {
        return out6HDShape_[3] * out6HDShape_[4];
    }
    CATLASS_HOST_DEVICE
    Index const alignCout() const
    {
        return out6HDShape_[2] * out6HDShape_[5];
    }
    CATLASS_HOST_DEVICE
    Index const wicin0() const
    {
        return fmap6HDShape_[4] * fmap6HDShape_[5];
    }
    CATLASS_HOST_DEVICE
    Index const khkwcin0() const
    {
        return filterFracZ3DShape_[2] * filterFracZ3DShape_[3] * filterFracZ3DShape_[6];
    }
    CATLASS_HOST_DEVICE
    Index const alignCinKhKwKd() const
    {
        return filterFracZ3DShape_[0] * filterFracZ3DShape_[1] * filterFracZ3DShape_[2] * filterFracZ3DShape_[3] *
               filterFracZ3DShape_[6];
    }
    CATLASS_HOST_DEVICE
    Index const kdcin1() const
    {
        return filterFracZ3DShape_[0] * filterFracZ3DShape_[1];
    }
    CATLASS_HOST_DEVICE
    Index const fmapOneBatchSize() const
    {
        return fmap6HDShape_[1] * fmap6HDShape_[2] * fmap6HDShape_[3] * fmap6HDShape_[4] * fmap6HDShape_[5];
    }
    CATLASS_HOST_DEVICE
    Index const outputOneBatchSize() const
    {
        return out6HDShape_[1] * out6HDShape_[2] * out6HDShape_[3] * out6HDShape_[4] * out6HDShape_[5];
    }
};

template <uint32_t noCnt_ = 1, uint32_t doCnt_ = 1, uint32_t co1Cnt_ = 1, uint32_t howoCnt_ = 1>
struct ConvCoreShape {
    static uint32_t const noCnt = noCnt_;
    static uint32_t const doCnt = doCnt_;
    static uint32_t const co1Cnt = co1Cnt_;
    static uint32_t const howoCnt = howoCnt_;

    /// Returns a Coord object
    CATLASS_HOST_DEVICE
    static Coord<4> ToCoord()
    {
        return MakeCoord(noCnt, doCnt, co1Cnt, howoCnt);
    }
};

template <uint32_t mAL1_ = 1, uint32_t Kd_ = 1, uint32_t Ci1_ = 1>
struct ConvFmapL1Shape {
    static uint32_t constexpr mAL1 = mAL1_;
    static uint32_t constexpr Kd = Kd_;
    static uint32_t constexpr Ci1 = Ci1_;

    /// Returns a Coord object
    CATLASS_HOST_DEVICE
    static Coord<3> ToCoord()
    {
        return MakeCoord(mAL1, Kd, Ci1);
    }
};

template <uint32_t Kd_ = 1, uint32_t Ci1_ = 1, uint32_t nBL1_ = 1>
struct ConvFilterL1Shape {
    static uint32_t constexpr Kd = Kd_;
    static uint32_t constexpr Ci1 = Ci1_;
    static uint32_t constexpr nBL1 = nBL1_;

    /// Returns a Coord object
    CATLASS_HOST_DEVICE
    static Coord<3> ToCoord()
    {
        return MakeCoord(Kd, Ci1, nBL1);
    }
};

template <uint32_t mL0_ = 1, uint32_t kL0_ = 1, uint32_t nL0_ = 1>
struct ConvL0Shape {
    static uint32_t constexpr mL0 = mL0_;
    static uint32_t constexpr kL0 = kL0_;
    static uint32_t constexpr nL0 = nL0_;

    /// Returns a Coord object
    CATLASS_HOST_DEVICE
    static Coord<3> ToCoord()
    {
        return MakeCoord(mL0, kL0, nL0);
    }
};

struct Conv3d6HdCoord : public Coord<4, uint32_t> {
    using Index = uint32_t;

    using Base = Coord<4, Index>;

    static constexpr int N_INDEX = 0;
    static constexpr int D_INDEX = 1;
    static constexpr int C1_INDEX = 2;
    static constexpr int HW_INDEX = 3;

    /// Default ctor
    CATLASS_HOST_DEVICE
    Conv3d6HdCoord()
    {}

    CATLASS_HOST_DEVICE
    Conv3d6HdCoord(Coord<4, Index> const& coord) : Base(coord)
    {}

    CATLASS_HOST_DEVICE
    Conv3d6HdCoord(Index n, Index d, Index c1, Index hw) : Base(MakeCoord(n, d, c1, hw))
    {}

    CATLASS_HOST_DEVICE
    Index const& n() const
    {
        return this->At(N_INDEX);
    }
    CATLASS_HOST_DEVICE
    Index& n()
    {
        return this->At(N_INDEX);
    }

    CATLASS_HOST_DEVICE
    Index const& d() const
    {
        return this->At(D_INDEX);
    }
    CATLASS_HOST_DEVICE
    Index& d()
    {
        return this->At(D_INDEX);
    }

    CATLASS_HOST_DEVICE
    Index const& c1() const
    {
        return this->At(C1_INDEX);
    }
    CATLASS_HOST_DEVICE
    Index& c1()
    {
        return this->At(C1_INDEX);
    }

    CATLASS_HOST_DEVICE
    Index const& hw() const
    {
        return this->At(HW_INDEX);
    }
    CATLASS_HOST_DEVICE
    Index& hw()
    {
        return this->At(HW_INDEX);
    }
};

struct Conv3dFracZ3dCoord : public Coord<2, uint32_t> {
    using Index = uint32_t;

    using Base = Coord<2, Index>;

    static constexpr int KDC1KHKW_INDEX = 0;
    static constexpr int N1_INDEX = 1;

    /// Default ctor
    CATLASS_HOST_DEVICE
    Conv3dFracZ3dCoord()
    {}

    CATLASS_HOST_DEVICE
    Conv3dFracZ3dCoord(Index kdc1khkw, Index n1) : Base(MakeCoord(kdc1khkw, n1))
    {}

    CATLASS_HOST_DEVICE
    Index const& kdc1khkw() const
    {
        return this->At(KDC1KHKW_INDEX);
    }
    CATLASS_HOST_DEVICE
    Index& kdc1khkw()
    {
        return this->At(KDC1KHKW_INDEX);
    }

    CATLASS_HOST_DEVICE
    Index const& n1() const
    {
        return this->At(N1_INDEX);
    }
    CATLASS_HOST_DEVICE
    Index& n1()
    {
        return this->At(N1_INDEX);
    }
};

/////////////////// Shapes and Coords for Conv2d ///////////////////

template <
    uint32_t Ho_ = 1, uint32_t Wo_ = 1,
    uint32_t Cin1_ = 1>
struct Conv2dFmapL1Shape { // (Ho, Wo, Cin1)
    static constexpr uint32_t Ho = Ho_;
    static constexpr uint32_t Wo = Wo_;
    static constexpr uint32_t Cin1 = Cin1_;

    /// Returns a Coord object
    CATLASS_HOST_DEVICE
    static Coord<3> ToCoord()
    {
        return MakeCoord(Ho, Wo, Cin1);
    }
};

template <
    uint32_t Cout_ = 16,
    uint32_t Cin1_ = 1>
struct Conv2dFilterL1Shape { // (Cout, Cin1)
    static constexpr uint32_t Cout = Cout_;
    static constexpr uint32_t Cin1 = Cin1_;

    /// Returns a Coord object
    CATLASS_HOST_DEVICE
    static Coord<2> ToCoord()
    {
        return MakeCoord(Cout, Cin1);
    }
};

template <uint32_t M_ = 16, uint32_t N_ = 16, uint32_t K_ = 16>
struct Conv2dL0Shape {
    static constexpr uint32_t M = M_;
    static constexpr uint32_t N = N_;
    static constexpr uint32_t K = K_;

    /// Returns a Coord object
    CATLASS_HOST_DEVICE
    static Coord<3> ToCoord()
    {
        return MakeCoord(M, N, K);
    }
};

struct Conv2dFmapCoord : public Coord<5, uint32_t> { // (Batch, C1, H, W, C0)
public:
    /// Integer-valued index
    using Index = uint32_t;

    /// Base type is a Coord of rank=5
    using Base = Coord<5, Index>;

    /// LongIndex type
    using LongIndex = typename Base::LongIndex;

    /// dimensions
    static constexpr uint32_t BATCH_INDEX = 0;
    static constexpr uint32_t C1_INDEX = 1;
    static constexpr uint32_t H_INDEX = 2;
    static constexpr uint32_t W_INDEX = 3;
    static constexpr uint32_t C0_INDEX = 4;

    /// Default ctor
    CATLASS_HOST_DEVICE
    Conv2dFmapCoord()
    {}

    /// Constructs from Coord<5>
    CATLASS_HOST_DEVICE
    Conv2dFmapCoord(Coord<5, Index> const& coord) : Base(coord)
    {}

    /// Helper to construct from C1, H, W, C0
    CATLASS_HOST_DEVICE
    Conv2dFmapCoord(Index batch, Index c1, Index h, Index w, Index c0) : Base(MakeCoord(batch, c1, h, w, c0))
    {}

    CATLASS_HOST_DEVICE
    Conv2dFmapCoord(LongIndex batch, LongIndex c1, LongIndex h, LongIndex w, LongIndex c0)
        : Base(MakeCoord(Index(batch), Index(c1), Index(h), Index(w), Index(c0)))
    {}

    CATLASS_HOST_DEVICE
    Index const& c1() const
    {
        return this->At(C1_INDEX);
    }
    CATLASS_HOST_DEVICE
    Index& c1()
    {
        return this->At(C1_INDEX);
    }

    CATLASS_HOST_DEVICE
    Index const& batch() const
    {
        return this->At(BATCH_INDEX);
    }
    CATLASS_HOST_DEVICE
    Index& batch()
    {
        return this->At(BATCH_INDEX);
    }

    CATLASS_HOST_DEVICE
    Index const& h() const
    {
        return this->At(H_INDEX);
    }
    CATLASS_HOST_DEVICE
    Index& h()
    {
        return this->At(H_INDEX);
    }

    CATLASS_HOST_DEVICE
    Index const& w() const
    {
        return this->At(W_INDEX);
    }
    CATLASS_HOST_DEVICE
    Index& w()
    {
        return this->At(W_INDEX);
    }

    CATLASS_HOST_DEVICE
    Index const& c0() const
    {
        return this->At(C0_INDEX);
    }
    CATLASS_HOST_DEVICE
    Index& c0()
    {
        return this->At(C0_INDEX);
    }

    /// Element-wise addition
    CATLASS_HOST_DEVICE
    Conv2dFmapCoord operator+(Base const& b) const
    {
        return Conv2dFmapCoord(Base::operator+(b));
    }

    /// In-place addition
    CATLASS_HOST_DEVICE
    Conv2dFmapCoord& operator+=(Base const& b)
    {
        Base::operator+=(b);
        return *this;
    }
};

struct Conv2dFilterCoord : public Coord<5, uint32_t> { // (Cin1, Kh, Kw, Cout, C0)
public:
    /// Integer-valued index
    using Index = uint32_t;

    /// Base type is a Coord of rank=5
    using Base = Coord<5, Index>;

    /// LongIndex type
    using LongIndex = typename Base::LongIndex;

    /// dimensions
    static constexpr uint32_t CIN1_INDEX = 0;
    static constexpr uint32_t KH_INDEX = 1;
    static constexpr uint32_t KW_INDEX = 2;
    static constexpr uint32_t COUT_INDEX = 3;
    static constexpr uint32_t C0_INDEX = 4;

    /// Default ctor
    CATLASS_HOST_DEVICE
    Conv2dFilterCoord()
    {}

    /// Constructs from Coord<5>
    CATLASS_HOST_DEVICE
    Conv2dFilterCoord(Coord<5, Index> const& coord) : Base(coord)
    {}

    /// Helper to construct from Cin1, Kh, Kw, Cout, C0
    CATLASS_HOST_DEVICE
    Conv2dFilterCoord(Index cin1, Index kh, Index kw, Index cout, Index c0) : Base(MakeCoord(cin1, kh, kw, cout, c0))
    {}

    CATLASS_HOST_DEVICE
    Conv2dFilterCoord(LongIndex cin1, LongIndex kh, LongIndex kw, LongIndex cout, LongIndex c0)
        : Base(MakeCoord(Index(cin1), Index(kh), Index(kw), Index(cout), Index(c0)))
    {}

    CATLASS_HOST_DEVICE
    Index const& cin1() const
    {
        return this->At(CIN1_INDEX);
    }
    CATLASS_HOST_DEVICE
    Index& cin1()
    {
        return this->At(CIN1_INDEX);
    }

    CATLASS_HOST_DEVICE
    Index const& kh() const
    {
        return this->At(KH_INDEX);
    }
    CATLASS_HOST_DEVICE
    Index& kh()
    {
        return this->At(KH_INDEX);
    }

    CATLASS_HOST_DEVICE
    Index const& kw() const
    {
        return this->At(KW_INDEX);
    }
    CATLASS_HOST_DEVICE
    Index& kw()
    {
        return this->At(KW_INDEX);
    }

    CATLASS_HOST_DEVICE
    Index const& cout() const
    {
        return this->At(COUT_INDEX);
    }
    CATLASS_HOST_DEVICE
    Index& cout()
    {
        return this->At(COUT_INDEX);
    }

    CATLASS_HOST_DEVICE
    Index const& c0() const
    {
        return this->At(C0_INDEX);
    }
    CATLASS_HOST_DEVICE
    Index& c0()
    {
        return this->At(C0_INDEX);
    }

    /// Element-wise addition
    CATLASS_HOST_DEVICE
    Conv2dFilterCoord operator+(Base const& b) const
    {
        return Conv2dFilterCoord(Base::operator+(b));
    }

    /// In-place addition
    CATLASS_HOST_DEVICE
    Conv2dFilterCoord& operator+=(Base const& b)
    {
        Base::operator+=(b);
        return *this;
    }
};

struct Conv2dHoWoCoCoord : public Coord<3, uint32_t> { // (Ho, Wo, Cout)
public:
    /// Integer-valued index
    using Index = uint32_t;

    /// Base type is a Coord of rank=3
    using Base = Coord<3, Index>;

    /// LongIndex type
    using LongIndex = typename Base::LongIndex;

    /// dimensions
    static constexpr uint32_t HO_INDEX = 0;
    static constexpr uint32_t WO_INDEX = 1;
    static constexpr uint32_t COUT_INDEX = 2;

    /// Default ctor
    CATLASS_HOST_DEVICE
    Conv2dHoWoCoCoord()
    {}

    /// Constructs from Coord<3>
    CATLASS_HOST_DEVICE
    Conv2dHoWoCoCoord(Coord<3, Index> const& coord) : Base(coord)
    {}

    /// Helper to construct from Ho, Wo, Cout
    CATLASS_HOST_DEVICE
    Conv2dHoWoCoCoord(Index ho, Index wo, Index cout) : Base(MakeCoord(ho, wo, cout))
    {}

    CATLASS_HOST_DEVICE
    Conv2dHoWoCoCoord(LongIndex ho, LongIndex wo, LongIndex cout) : Base(MakeCoord(Index(ho), Index(wo), Index(cout)))
    {}

    CATLASS_HOST_DEVICE
    Index const& ho() const
    {
        return this->At(HO_INDEX);
    }

    CATLASS_HOST_DEVICE
    Index& ho()
    {
        return this->At(HO_INDEX);
    }

    CATLASS_HOST_DEVICE
    Index const& wo() const
    {
        return this->At(WO_INDEX);
    }

    CATLASS_HOST_DEVICE
    Index& wo()
    {
        return this->At(WO_INDEX);
    }

    CATLASS_HOST_DEVICE
    Index howo() const
    {
        return this->At(HO_INDEX) * this->At(WO_INDEX);
    }

    CATLASS_HOST_DEVICE
    Index const& cout() const
    {
        return this->At(COUT_INDEX);
    }

    CATLASS_HOST_DEVICE
    Index& cout()
    {
        return this->At(COUT_INDEX);
    }

    /// Element-wise addition
    CATLASS_HOST_DEVICE
    Conv2dHoWoCoCoord operator+(Base const& b) const
    {
        return Conv2dHoWoCoCoord(Base::operator+(b));
    }

    /// In-place addition
    CATLASS_HOST_DEVICE
    Conv2dHoWoCoCoord& operator+=(Base const& b)
    {
        Base::operator+=(b);
        return *this;
    }
};

struct Conv2dCoord : public Coord<5, uint32_t> { // (Batch, H, W, Cout, Cin1)
public:
    /// Integer-valued index
    using Index = uint32_t;

    /// Base type is a Coord of rank=5
    using Base = Coord<5, Index>;

    /// LongIndex type
    using LongIndex = typename Base::LongIndex;

    /// dimensions
    static constexpr uint32_t BATCH_INDEX = 0;
    static constexpr uint32_t H_INDEX = 1;
    static constexpr uint32_t W_INDEX = 2;
    static constexpr uint32_t COUT_INDEX = 3;
    static constexpr uint32_t CIN1_INDEX = 4;

    /// Default ctor
    CATLASS_HOST_DEVICE
    Conv2dCoord()
    {}

    /// Constructs from Coord<5>
    CATLASS_HOST_DEVICE
    Conv2dCoord(Coord<5, Index> const& coord) : Base(coord)
    {}

    /// Helper to construct from Batch, H, W, Cout, Cin1
    CATLASS_HOST_DEVICE
    Conv2dCoord(Index batch, Index h, Index w, Index cout, Index cin1) : Base(MakeCoord(batch, h, w, cout, cin1))
    {}

    CATLASS_HOST_DEVICE
    Conv2dCoord(LongIndex batch, LongIndex h, LongIndex w, LongIndex cout, LongIndex cin1)
        : Base(MakeCoord(Index(batch), Index(h), Index(w), Index(cout), Index(cin1)))
    {}

    CATLASS_HOST_DEVICE
    Index const& batch() const
    {
        return this->At(BATCH_INDEX);
    }
    CATLASS_HOST_DEVICE
    Index& batch()
    {
        return this->At(BATCH_INDEX);
    }

    CATLASS_HOST_DEVICE
    Index const& h() const
    {
        return this->At(H_INDEX);
    }
    CATLASS_HOST_DEVICE
    Index& h()
    {
        return this->At(H_INDEX);
    }

    CATLASS_HOST_DEVICE
    Index const& w() const
    {
        return this->At(W_INDEX);
    }
    CATLASS_HOST_DEVICE
    Index& w()
    {
        return this->At(W_INDEX);
    }

    CATLASS_HOST_DEVICE
    Index const& cout() const
    {
        return this->At(COUT_INDEX);
    }
    CATLASS_HOST_DEVICE
    Index& cout()
    {
        return this->At(COUT_INDEX);
    }

    CATLASS_HOST_DEVICE
    Index const& cin1() const
    {
        return this->At(CIN1_INDEX);
    }
    CATLASS_HOST_DEVICE
    Index& cin1()
    {
        return this->At(CIN1_INDEX);
    }

    /// Element-wise addition
    CATLASS_HOST_DEVICE
    Conv2dCoord operator+(Base const& b) const
    {
        return Conv2dCoord(Base::operator+(b));
    }

    /// In-place addition
    CATLASS_HOST_DEVICE
    Conv2dCoord& operator+=(Base const& b)
    {
        Base::operator+=(b);
        return *this;
    }

    CATLASS_HOST_DEVICE
    auto GetHoWoCoCoord() const
    {
        return this->GetCoordByAxis<H_INDEX, W_INDEX, COUT_INDEX>();
    }
};

class Conv2dFilterParams {
public:
    typedef uint8_t ShortIndex;
    typedef uint32_t Index;
    static constexpr uint32_t C0 = 16;
    using Ks = Coord<2, ShortIndex>;
    using Pads = Coord<4, ShortIndex>;
    using Strides = Coord<2, ShortIndex>;
    using Dilations = Coord<2, ShortIndex>;

private:
    Ks ks;
    Pads pads;
    Strides strides;
    Dilations dilations;

public:
    Conv2dFilterParams(
        ShortIndex kh = 0, ShortIndex kw = 0, ShortIndex padLeft = 0, ShortIndex padRight = 0, ShortIndex padTop = 0,
        ShortIndex padBottom = 0, ShortIndex strideH = 0, ShortIndex strideW = 0, ShortIndex dilationH = 0,
        ShortIndex dilationW = 0)
        : ks(MakeCoord(kh, kw)),
          pads(MakeCoord(padLeft, padRight, padTop, padBottom)),
          strides(MakeCoord(strideH, strideW)),
          dilations(MakeCoord(dilationH, dilationW))
    {}

    CATLASS_HOST_DEVICE
    ShortIndex const& kh() const
    {
        return this->ks[0];
    }
    CATLASS_HOST_DEVICE
    ShortIndex& kh()
    {
        return this->ks[0];
    }

    CATLASS_HOST_DEVICE
    ShortIndex const& kw() const
    {
        return this->ks[1];
    }
    CATLASS_HOST_DEVICE
    ShortIndex& kw()
    {
        return this->ks[1];
    }

    CATLASS_HOST_DEVICE
    ShortIndex const& padLeft() const
    {
        return this->pads[0];
    }
    CATLASS_HOST_DEVICE
    ShortIndex const& padLeft()
    {
        return this->pads[0];
    }

    CATLASS_HOST_DEVICE
    ShortIndex const& padRight() const
    {
        return this->pads[1];
    }
    CATLASS_HOST_DEVICE
    ShortIndex const& padRight()
    {
        return this->pads[1];
    }

    CATLASS_HOST_DEVICE
    ShortIndex const& padTop() const
    {
        return this->pads[2];
    }
    CATLASS_HOST_DEVICE
    ShortIndex const& padTop()
    {
        return this->pads[2];
    }

    CATLASS_HOST_DEVICE
    ShortIndex const& padBottom() const
    {
        return this->pads[3];
    }
    CATLASS_HOST_DEVICE
    ShortIndex const& padBottom()
    {
        return this->pads[3];
    }

    CATLASS_HOST_DEVICE
    ShortIndex const& strideH() const
    {
        return this->strides[0];
    }
    CATLASS_HOST_DEVICE
    ShortIndex const& strideH()
    {
        return this->strides[0];
    }

    CATLASS_HOST_DEVICE
    ShortIndex const& strideW() const
    {
        return this->strides[1];
    }
    CATLASS_HOST_DEVICE
    ShortIndex const& strideW()
    {
        return this->strides[1];
    }

    CATLASS_HOST_DEVICE
    ShortIndex const& dilationH() const
    {
        return this->dilations[0];
    }
    CATLASS_HOST_DEVICE
    ShortIndex const& dilationH()
    {
        return this->dilations[0];
    }

    CATLASS_HOST_DEVICE
    ShortIndex const& dilationW() const
    {
        return this->dilations[1];
    }
    CATLASS_HOST_DEVICE
    ShortIndex const& dilationW()
    {
        return this->dilations[1];
    }
};

struct Conv2dParams {
public:
    typedef uint8_t ShortIndex;
    typedef uint32_t Index;
    static constexpr uint32_t C0 = 16;
    using Pads = Coord<4, ShortIndex>;
    using Strides = Coord<2, ShortIndex>;
    using Dilations = Coord<2, ShortIndex>;

private:
    // Batch, Hi, Wi, Cin, Cout, Kh, Kw
    Conv2dFmapCoord fmapShape;     // {Batch, Cin1, Hi, Wi, C0}
    Conv2dFilterCoord filterShape; // {Cin1, Kh, Kw, Cout, C0}
    Conv2dFmapCoord outputShape;   // {Batch, Cout1, Ho, Wo, C0}
    Conv2dFilterParams configs;    // {Ks, Pads, Strides, Dilations}
    Conv2dCoord postIm2colShape;   // {Batch, Ho, Wo, Cout, Cin1}
public:
    /// Default ctor
    CATLASS_HOST_DEVICE
    Conv2dParams()
    {}

    CATLASS_HOST_DEVICE
    Conv2dParams(
        Index batch, Index hi, Index wi, Index cin, Index cout, ShortIndex kh, ShortIndex kw, ShortIndex padLeft,
        ShortIndex padRight, ShortIndex padTop, ShortIndex padBottom, ShortIndex strideH, ShortIndex strideW,
        ShortIndex dilationH, ShortIndex dilationW)
        : fmapShape(MakeCoord(batch, CeilDiv(cin, C0), hi, wi, C0)),
          filterShape(MakeCoord(CeilDiv(cin, C0), (Index)kh, (Index)kw, cout, C0)),
          configs(kh, kw, padLeft, padRight, padTop, padBottom, strideH, strideW, dilationH, dilationW)
    {
        Index cout1 = CeilDiv(cout, C0);
        Index ho = static_cast<Index>(ConvOutputSize(hi, padTop + padBottom, kh, strideH, dilationH));
        Index wo = static_cast<Index>(ConvOutputSize(wi, padLeft + padRight, kw, strideW, dilationW));
        outputShape = MakeCoord(batch, cout1, ho, wo, C0);
        postIm2colShape = MakeCoord(batch, ho, wo, cout, filterShape.cin1());
    }

    CATLASS_HOST_DEVICE
    static Conv2dParams MakeConv2dParams(
        const Index* dataSizes,        // [Batch, Hi, Wi, Cin, Cout]
        const ShortIndex* filterSizes, // [Kh, Kw]
        const ShortIndex* pads,        // [padLeft, padRight, padTop, padBottom]
        const ShortIndex* strides,     // [strideH, strideW]
        const ShortIndex* dilations)   // [dilationH, dilationW]
    {
        return Conv2dParams(
            dataSizes[0], dataSizes[1], dataSizes[2], dataSizes[3], dataSizes[4], filterSizes[0], filterSizes[1],
            pads[0], pads[1], pads[2], pads[3], strides[0], strides[1], dilations[0], dilations[1]);
    }

    CATLASS_HOST_DEVICE
    Conv2dFilterParams const& getFilterParams() const
    {
        return this->configs;
    }

    CATLASS_HOST_DEVICE
    Conv2dFmapCoord const& getOutputShape() const
    {
        return this->outputShape;
    }

    CATLASS_HOST_DEVICE
    Conv2dCoord const& getPostIm2colShape() const
    {
        return this->postIm2colShape;
    }

    CATLASS_HOST_DEVICE
    Index const& batch() const
    {
        return this->fmapShape.batch();
    }
    CATLASS_HOST_DEVICE
    Index& batch()
    {
        return this->fmapShape.batch();
    }

    CATLASS_HOST_DEVICE
    Index const& hi() const
    {
        return this->fmapShape.h();
    }
    CATLASS_HOST_DEVICE
    Index& hi()
    {
        return this->fmapShape.h();
    }

    CATLASS_HOST_DEVICE
    Index const& wi() const
    {
        return this->fmapShape.w();
    }
    CATLASS_HOST_DEVICE
    Index& wi()
    {
        return this->fmapShape.w();
    }

    CATLASS_HOST_DEVICE
    Index cin() const
    {
        return this->fmapShape.c1() * C0;
    }

    CATLASS_HOST_DEVICE
    Index const& cin1() const
    {
        return this->fmapShape.c1();
    }
    CATLASS_HOST_DEVICE
    Index& cin1()
    {
        return this->fmapShape.c1();
    }

    CATLASS_HOST_DEVICE
    Index const& cout() const
    {
        return this->filterShape.cout();
    }
    CATLASS_HOST_DEVICE
    Index& cout()
    {
        return this->filterShape.cout();
    }

    CATLASS_HOST_DEVICE
    Index const& cout1() const
    {
        return this->outputShape.c1();
    }
    CATLASS_HOST_DEVICE
    Index& cout1()
    {
        return this->outputShape.c1();
    }

    CATLASS_HOST_DEVICE
    Index coutRound() const
    {
        return (this->filterShape.cout() + C0 - 1) / C0 * C0;
    }

    CATLASS_HOST_DEVICE
    Index const& ho() const
    {
        return this->outputShape.h();
    }
    CATLASS_HOST_DEVICE
    Index& ho()
    {
        return this->outputShape.h();
    }

    CATLASS_HOST_DEVICE
    Index const& wo() const
    {
        return this->outputShape.w();
    }
    CATLASS_HOST_DEVICE
    Index& wo()
    {
        return this->outputShape.w();
    }

    CATLASS_HOST_DEVICE
    Index howo() const
    {
        return this->outputShape.h() * this->outputShape.w();
    }

    CATLASS_HOST_DEVICE
    Index howoRound() const
    {
        return (this->howo() + C0 - 1) / C0 * C0;
    }

    CATLASS_HOST_DEVICE
    ShortIndex const& kh() const
    {
        return this->configs.kh();
    }
    CATLASS_HOST_DEVICE
    ShortIndex& kh()
    {
        return this->configs.kh();
    }

    CATLASS_HOST_DEVICE
    ShortIndex const& kw() const
    {
        return this->configs.kw();
    }
    CATLASS_HOST_DEVICE
    ShortIndex& kw()
    {
        return this->configs.kw();
    }

    CATLASS_HOST_DEVICE
    ShortIndex const& padTop() const
    {
        return this->configs.padTop();
    }
    CATLASS_HOST_DEVICE
    ShortIndex const& padTop()
    {
        return this->configs.padTop();
    }

    CATLASS_HOST_DEVICE
    ShortIndex const& padBottom() const
    {
        return this->configs.padBottom();
    }
    CATLASS_HOST_DEVICE
    ShortIndex const& padBottom()
    {
        return this->configs.padBottom();
    }

    CATLASS_HOST_DEVICE
    ShortIndex const& padLeft() const
    {
        return this->configs.padLeft();
    }
    CATLASS_HOST_DEVICE
    ShortIndex const& padLeft()
    {
        return this->configs.padLeft();
    }

    CATLASS_HOST_DEVICE
    ShortIndex const& padRight() const
    {
        return this->configs.padRight();
    }
    CATLASS_HOST_DEVICE
    ShortIndex const& padRight()
    {
        return this->configs.padRight();
    }

    CATLASS_HOST_DEVICE
    ShortIndex const& strideH() const
    {
        return this->configs.strideH();
    }
    CATLASS_HOST_DEVICE
    ShortIndex const& strideH()
    {
        return this->configs.strideH();
    }

    CATLASS_HOST_DEVICE
    ShortIndex const& strideW() const
    {
        return this->configs.strideW();
    }
    CATLASS_HOST_DEVICE
    ShortIndex const& strideW()
    {
        return this->configs.strideW();
    }

    CATLASS_HOST_DEVICE
    ShortIndex const& dilationH() const
    {
        return this->configs.dilationH();
    }
    CATLASS_HOST_DEVICE
    ShortIndex const& dilationH()
    {
        return this->configs.dilationH();
    }

    CATLASS_HOST_DEVICE
    ShortIndex const& dilationW() const
    {
        return this->configs.dilationW();
    }
    CATLASS_HOST_DEVICE
    ShortIndex const& dilationW()
    {
        return this->configs.dilationW();
    }
};

/// Field limits for the Ascend 950 Conv3D Load3D path. Spatial fields apply to H/W.
struct Conv3dLoad3dLimits {
    static constexpr uint32_t MAX_STRIDE_HW = 63;
    static constexpr uint32_t MAX_DILATION_HW = UINT8_MAX;
    static constexpr uint32_t MAX_PADDING_HW = UINT8_MAX;
    static constexpr uint32_t MAX_FILTER_HW = 511;
    static constexpr uint32_t MAX_K_PER_PLANE = UINT16_MAX;
    static constexpr uint32_t MAX_L1_SPATIAL = UINT16_MAX;
    static constexpr uint32_t MAX_L1_CHANNELS = UINT16_MAX;
};

/// NCDHW problem parameters with the unpadded input channel count.
struct Conv3dNcdhwParams : Conv3dParams {
    CATLASS_HOST_DEVICE
    Conv3dNcdhwParams() : Conv3dParams(), cin_(cin1() * cin0())
    {}

    CATLASS_HOST_DEVICE
    Conv3dNcdhwParams(Conv3dParams const& problem, Index cin) : Conv3dParams(problem), cin_(cin)
    {}

    CATLASS_HOST_DEVICE
    Index const& cin() const
    {
        return cin_;
    }

    /// Construct a Conv3D problem whose tensors are physically NCDHW.
    /// fmapShape: [N, Cin, Di, Hi, Wi], filterShape: [Cout, Cin, Kd, Kh, Kw].
    CATLASS_HOST_DEVICE
    static bool TryMakeConvCoordNcdhw(
        const uint32_t* fmapShape, const uint32_t* filterShape, const uint32_t* paddings, const uint32_t* strides,
        const uint32_t* dilations, Conv3dNcdhwParams& result)
    {
        if (fmapShape[0] == 0 || fmapShape[1] == 0 || filterShape[0] == 0 || fmapShape[1] != filterShape[1]) {
            return false;
        }

        const uint64_t cin1 = (uint64_t(fmapShape[1]) + N0 - 1) / N0;
        const uint64_t cout1 = (uint64_t(filterShape[0]) + N0 - 1) / N0;
        uint64_t reduction = cin1 * N0;
        if (reduction > UINT32_MAX || cout1 * N0 > UINT32_MAX) {
            return false;
        }

        Index output[3];
        for (uint32_t axis = 0; axis < 3; ++axis) {
            if (!TryOutputSize(
                    fmapShape[axis + 2], filterShape[axis + 2], paddings[axis], strides[axis], dilations[axis],
                    output[axis])) {
                return false;
            }
            const Index kernel = filterShape[axis + 2];
            if (reduction > UINT32_MAX / kernel) {
                return false;
            }
            reduction *= kernel;
        }
        // FlatM aligns the output H/W product to a channel group in a 32-bit index.
        if (uint64_t(output[1]) * output[2] > UINT32_MAX - (N0 - 1)) {
            return false;
        }

        const Index cinGroups = static_cast<Index>(cin1);
        const Index coutGroups = static_cast<Index>(cout1);
        result = Conv3dNcdhwParams(
            Conv3dParams(
                fmapShape[0], fmapShape[2], cinGroups, fmapShape[3], fmapShape[4], N0, filterShape[2], filterShape[3],
                filterShape[4], coutGroups, output[0], output[1], output[2], coutGroups, filterShape[0], paddings[0],
                paddings[1], paddings[2], strides[0], strides[1], strides[2], dilations[0], dilations[1], dilations[2]),
            fmapShape[1]);
        return true;
    }

private:
    CATLASS_HOST_DEVICE
    static bool TryOutputSize(Index input, Index kernel, Index pad, Index stride, Index dilation, Index& output)
    {
        if (input == 0 || kernel == 0 || stride == 0 || dilation == 0) {
            return false;
        }
        const uint64_t padded = uint64_t(input) + uint64_t(pad) * 2;
        const uint64_t effective = uint64_t(dilation) * (kernel - 1) + 1;
        if (effective > padded || effective > UINT32_MAX) {
            return false;
        }
        const uint64_t size = (padded - effective) / stride + 1;
        if (size > UINT32_MAX) {
            return false;
        }
        output = static_cast<Index>(size);
        return true;
    }

    Index cin_;
};

/// Conv3D output tile extents. FlatM uses a linear M interval; HW uses an H/W rectangle.
template <uint32_t nTile_ = 1, uint32_t doTile_ = 1, uint32_t co1Tile_ = 1, uint32_t hoTile_ = 1, uint32_t woTile_ = 16>
struct Conv3dOutputTileShape {
    static_assert(nTile_ > 0 && doTile_ > 0 && co1Tile_ > 0 && hoTile_ > 0 && woTile_ > 0, "Invalid Conv3D tile");

    static bool constexpr IS_FIXED_OUTPUT_TILE = true;
    static uint32_t constexpr nTile = nTile_;
    static uint32_t constexpr doTile = doTile_;
    static uint32_t constexpr co1Tile = co1Tile_;
    static uint32_t constexpr hoTile = hoTile_;
    static uint32_t constexpr woTile = woTile_;
};

/// Logical Conv3D output coordinate: (N, Do, Cout1, Ho, Wo).
struct Conv3dOutputCoord : public Coord<5, uint32_t> {
    using Index = uint32_t;
    using Base = Coord<5, Index>;

    CATLASS_HOST_DEVICE
    Conv3dOutputCoord()
    {}

    CATLASS_HOST_DEVICE
    Conv3dOutputCoord(Coord<5, Index> const& coord) : Base(coord)
    {}

    CATLASS_HOST_DEVICE
    Conv3dOutputCoord(Index n, Index d, Index c1, Index h, Index w) : Base(MakeCoord(n, d, c1, h, w))
    {}

    CATLASS_HOST_DEVICE Index const& n() const
    {
        return this->At(0);
    }
    CATLASS_HOST_DEVICE Index const& d() const
    {
        return this->At(1);
    }
    CATLASS_HOST_DEVICE Index const& c1() const
    {
        return this->At(2);
    }
    CATLASS_HOST_DEVICE Index const& h() const
    {
        return this->At(3);
    }
    CATLASS_HOST_DEVICE Index const& w() const
    {
        return this->At(4);
    }
};

/// Runtime Conv3D tile extents and derived loop/storage sizes.
/// Scheduling policy and Host search state do not belong to this parameter type.
struct Conv3dTileParams {
    Conv3dOutputCoord coreTile{};

    uint32_t mAL1 = 0;
    uint32_t aKPlanes = 0;
    uint32_t bKPlanes = 0;
    uint32_t nBL1 = 0;

    uint32_t mL0 = 0;
    uint32_t kL0 = 0;
    uint32_t nL0 = 0;

    // Host-derived loop geometry. Keep invariant divisions, modulo and tail
    // construction out of the device hot path. Per-core M/N tails remain a
    // Block concern because the final work region can be smaller.
    uint32_t kL0Loops = 0;
    uint32_t kL0Tail = 0;
    uint32_t aSegments = 0;
    uint32_t aKElements = 0;
    uint32_t aSegmentL0Loops = 0;
    uint32_t aKTailElements = 0;
    uint32_t bSegments = 0;
    uint32_t bKElements = 0;
    uint32_t bSegmentL0Loops = 0;
    uint32_t bKTailElements = 0;
    uint32_t mAL1DivmL0 = 0;
    uint32_t nBL1DivnL0 = 0;

    uint32_t al1StageBytes = 0;
    uint32_t bl1StageBytes = 0;
    uint32_t biasBytes = 0;
    uint32_t allocatedL1Bytes = 0;
    bool biasFullLoad = false;
};

// so the produced tile space is mSize() x nSize(), reduced over kSize()
// pixels.  Both structs describe physical tensors only: X/dY are plain
// contiguous NCHW / NCDHW, dW is plain contiguous OIHW / OIDHW.  There is no
// padding, no im2col, no channel-lane packing and no groups/transposed flag;
// those are either the block's private business or unsupported.
// ---------------------------------------------------------------------------

/// Shape of a conv2d weight-gradient problem (gradOutput, input -> gradWeight).
struct Conv2dWgradParams {
public:
    typedef uint32_t Index;

    Index batch{0}; // N of the forward convolution
    Index cin{0};   // forward input channels
    Index cout{0};  // forward output channels (dW's first axis)
    Index hi{0};    // forward input height
    Index wi{0};    // forward input width
    Index ho{0};    // gradOutput height
    Index wo{0};    // gradOutput width
    // Filter geometry and the backward "convolution config" stay at the full problem width so a
    // request wider than the descriptor fields is rejected by CanImplement() instead of being
    // truncated on its way in.
    Index kh{0};
    Index kw{0};
    Index strideH{1};
    Index strideW{1};
    Index dilationH{1};
    Index dilationW{1};
    Index padTop{0};
    Index padBottom{0};
    Index padLeft{0};
    Index padRight{0};

    CATLASS_HOST_DEVICE
    Conv2dWgradParams()
    {}

    CATLASS_HOST_DEVICE
    Conv2dWgradParams(
        Index batch_, Index cin_, Index cout_, Index hi_, Index wi_, Index ho_, Index wo_, Index kh_, Index kw_,
        Index strideH_, Index strideW_, Index dilationH_, Index dilationW_, Index padTop_, Index padBottom_,
        Index padLeft_, Index padRight_)
        : batch(batch_),
          cin(cin_),
          cout(cout_),
          hi(hi_),
          wi(wi_),
          ho(ho_),
          wo(wo_),
          kh(kh_),
          kw(kw_),
          strideH(strideH_),
          strideW(strideW_),
          dilationH(dilationH_),
          dilationW(dilationW_),
          padTop(padTop_),
          padBottom(padBottom_),
          padLeft(padLeft_),
          padRight(padRight_)
    {}

    /// Output positions of one batch: ho * wo.
    CATLASS_HOST_DEVICE
    Index howo() const
    {
        return ho * wo;
    }

    /// Reduction extent: batch * ho * wo.
    CATLASS_HOST_DEVICE
    Index kSize() const
    {
        return batch * howo();
    }

    /// Filter-gradient extent: cin * kh * kw.
    CATLASS_HOST_DEVICE
    Index nSize() const
    {
        return cin * kh * kw;
    }

    /// Output-channel extent (dW's first axis).
    CATLASS_HOST_DEVICE
    Index mSize() const
    {
        return cout;
    }
};

/// Shape of a conv3d weight-gradient problem (gradOutput, input -> gradWeight).
struct Conv3dWgradParams {
public:
    typedef uint32_t Index;

    Index batch{0};
    Index cin{0};
    Index cout{0};
    Index di{0};   // forward input depth
    Index hi{0};   // forward input height
    Index wi{0};   // forward input width
    Index dout{0}; // gradOutput depth
    Index ho{0};   // gradOutput height
    Index wo{0};   // gradOutput width
    // Full width for the same reason as Conv2dWgradParams: no silent truncation before CanImplement().
    Index kd{0};
    Index kh{0};
    Index kw{0};
    Index strideD{1};
    Index strideH{1};
    Index strideW{1};
    Index dilationD{1};
    Index dilationH{1};
    Index dilationW{1};
    Index padFront{0};
    Index padBack{0};
    Index padTop{0};
    Index padBottom{0};
    Index padLeft{0};
    Index padRight{0};

    CATLASS_HOST_DEVICE
    Conv3dWgradParams()
    {}

    CATLASS_HOST_DEVICE
    Conv3dWgradParams(
        Index batch_, Index cin_, Index cout_, Index di_, Index hi_, Index wi_, Index dout_, Index ho_, Index wo_,
        Index kd_, Index kh_, Index kw_, Index strideD_, Index strideH_, Index strideW_, Index dilationD_,
        Index dilationH_, Index dilationW_, Index padFront_, Index padBack_, Index padTop_, Index padBottom_,
        Index padLeft_, Index padRight_)
        : batch(batch_),
          cin(cin_),
          cout(cout_),
          di(di_),
          hi(hi_),
          wi(wi_),
          dout(dout_),
          ho(ho_),
          wo(wo_),
          kd(kd_),
          kh(kh_),
          kw(kw_),
          strideD(strideD_),
          strideH(strideH_),
          strideW(strideW_),
          dilationD(dilationD_),
          dilationH(dilationH_),
          dilationW(dilationW_),
          padFront(padFront_),
          padBack(padBack_),
          padTop(padTop_),
          padBottom(padBottom_),
          padLeft(padLeft_),
          padRight(padRight_)
    {}

    /// Output positions of one batch: dout * ho * wo.
    CATLASS_HOST_DEVICE
    Index dhowo() const
    {
        return dout * ho * wo;
    }

    /// Reduction extent: batch * dout * ho * wo.
    CATLASS_HOST_DEVICE
    Index kSize() const
    {
        return batch * dhowo();
    }

    /// Filter-gradient extent: cin * kd * kh * kw.
    CATLASS_HOST_DEVICE
    Index nSize() const
    {
        return cin * static_cast<Index>(kd) * static_cast<Index>(kh) * static_cast<Index>(kw);
    }

    /// Output-channel extent (dW's first axis).
    CATLASS_HOST_DEVICE
    Index mSize() const
    {
        return cout;
    }
};

// Weight-gradient L1 / L0 tile shapes.
//
// dY is staged as a [M, K] matrix (M = output channels, K = reduction
// positions); X is staged as the dense input window the reduction covers, so
// its shape is the window extent plus the channel block.  N is always one C0
// channel block per MMAD, matching OIHW's [cout][cin] inner run.
template <uint32_t M_ = 64, uint32_t K_ = 128>
struct Conv3dWgradDyL1Shape {
    static constexpr uint32_t M = M_;
    static constexpr uint32_t K = K_;
};

template <uint32_t D_ = 4, uint32_t H_ = 8, uint32_t W_ = 8, uint32_t N_ = 64>
struct Conv3dWgradXL1Shape {
    static constexpr uint32_t D = D_;
    static constexpr uint32_t H = H_;
    static constexpr uint32_t W = W_;
    static constexpr uint32_t N = N_;
};

template <uint32_t M_ = 64, uint32_t N_ = 16, uint32_t K_ = 64>
struct Conv3dWgradL0Shape {
    static constexpr uint32_t M = M_;
    static constexpr uint32_t N = N_;
    static constexpr uint32_t K = K_;
};

/// L1 tile of the dY operand of a 2d weight gradient: [M = cout rows, K =
/// reduction pixels] staged as one matrix.
template <uint32_t M_ = 64, uint32_t K_ = 512>
struct Conv2dWgradDyL1Shape {
    static constexpr uint32_t M = M_;
    static constexpr uint32_t K = K_;
};

/// L1 window of the X operand of a 2d weight gradient.  `H`/`W` are the output
/// chunk (reduction rows/cols) whose receptive field is staged; `N` is the C0
/// channel block the Load3D unit reads at one filter position.
template <uint32_t H_ = 4, uint32_t W_ = 8, uint32_t N_ = 16>
struct Conv2dWgradXL1Shape {
    static constexpr uint32_t H = H_;
    static constexpr uint32_t W = W_;
    static constexpr uint32_t N = N_;
};

/// L0 tile of the wgrad pipeline: [M = cout, N = filter positions x C0, K =
/// reduction pixels per MMAD].
template <uint32_t M_ = 64, uint32_t N_ = 16, uint32_t K_ = 32>
struct Conv2dWgradL0Shape {
    static constexpr uint32_t M = M_;
    static constexpr uint32_t N = N_;
    static constexpr uint32_t K = K_;
};

/// Reduction chunk of one 3d wgrad task: the (dout, ho, wo) output box whose
/// pixels are the K extent, and whose receptive field is the input box staged
/// into L1.
template <uint32_t D_ = 1, uint32_t H_ = 4, uint32_t W_ = 8>
struct Conv3dWgradChunkShape {
    static constexpr uint32_t D = D_;
    static constexpr uint32_t H = H_;
    static constexpr uint32_t W = W_;
};

/// Field widths of the descriptors a weight-gradient block emits.  The LoadData3D filter/dilation/
/// pad fields are 8-bit and the extent fields are 16-bit, so a problem whose geometry exceeds them
/// cannot be expressed; the blocks reject it in CanImplement() rather than let the descriptor
/// truncate the value silently.
constexpr uint32_t WGRAD_FIELD_MAX_U8 = 255u;
constexpr uint32_t WGRAD_FIELD_MAX_U16 = 65535u;

/// Largest H/W stride the Load3D descriptor can carry.  The bit-mode descriptor both wgrad L0 reads
/// emit (Load3DBitModeConfig1 in the asc-devkit dav_3510 basic API) stores strideW and strideH in six
/// bits, so a larger value would be truncated to (stride & 0x3f) and the block would silently walk
/// the wrong window.  The depth stride never enters this descriptor -- the 3d block walks depth in
/// software -- so it keeps the 8-bit bound.
constexpr uint32_t WGRAD_LOAD3D_MAX_STRIDE_HW = 63u;

/// Long FP32 dot products lose low bits when contributions of opposite sign cancel.
/// Keep independent partials for a compensated reduction. Bound both the number
/// of passes over the partials and their total storage (64 MiB).
constexpr uint32_t WgradPartialCount(uint64_t reduction, uint64_t elements, uint32_t splitk)
{
    constexpr uint64_t LONG_REDUCTION = 65536;
    constexpr uint64_t TARGET_K = 128;
    constexpr uint64_t MAX_PARTS = 32768;
    constexpr uint64_t MAX_ELEMENTS = (64 * 1024 * 1024) / sizeof(float);
    if (reduction < LONG_REDUCTION || elements == 0) {
        return 1;
    }
    uint64_t const capacity = MAX_ELEMENTS / elements;
    uint64_t const limit = capacity < MAX_PARTS ? capacity : MAX_PARTS;
    if (limit < splitk || limit < 2) {
        return 1;
    }
    uint64_t const parts = (reduction - 1) / TARGET_K + 1;
    return static_cast<uint32_t>(parts < splitk ? splitk : (parts < limit ? parts : limit));
}

/// True when every conv2d wgrad attribute fits the fields the tile descriptors write.
CATLASS_HOST_DEVICE constexpr bool Wgrad2dFieldsFitHardware(Conv2dWgradParams const& p)
{
    return p.kh <= WGRAD_FIELD_MAX_U8 && p.kw <= WGRAD_FIELD_MAX_U8 && p.strideH <= WGRAD_LOAD3D_MAX_STRIDE_HW &&
           p.strideW <= WGRAD_LOAD3D_MAX_STRIDE_HW && p.dilationH <= WGRAD_FIELD_MAX_U8 &&
           p.dilationW <= WGRAD_FIELD_MAX_U8 && p.padTop <= WGRAD_FIELD_MAX_U8 && p.padBottom <= WGRAD_FIELD_MAX_U8 &&
           p.padLeft <= WGRAD_FIELD_MAX_U8 && p.padRight <= WGRAD_FIELD_MAX_U8 && p.kh * p.kw <= WGRAD_FIELD_MAX_U16 &&
           p.cin <= WGRAD_FIELD_MAX_U16 && p.cout <= WGRAD_FIELD_MAX_U16;
}

/// True when every conv3d wgrad attribute fits the fields the tile descriptors write.
CATLASS_HOST_DEVICE constexpr bool Wgrad3dFieldsFitHardware(Conv3dWgradParams const& p)
{
    return p.kd <= WGRAD_FIELD_MAX_U8 && p.kh <= WGRAD_FIELD_MAX_U8 && p.kw <= WGRAD_FIELD_MAX_U8 &&
           p.strideD <= WGRAD_FIELD_MAX_U8 && p.strideH <= WGRAD_LOAD3D_MAX_STRIDE_HW &&
           p.strideW <= WGRAD_LOAD3D_MAX_STRIDE_HW && p.dilationD <= WGRAD_FIELD_MAX_U8 &&
           p.dilationH <= WGRAD_FIELD_MAX_U8 && p.dilationW <= WGRAD_FIELD_MAX_U8 && p.padFront <= WGRAD_FIELD_MAX_U8 &&
           p.padBack <= WGRAD_FIELD_MAX_U8 && p.padTop <= WGRAD_FIELD_MAX_U8 && p.padBottom <= WGRAD_FIELD_MAX_U8 &&
           p.padLeft <= WGRAD_FIELD_MAX_U8 && p.padRight <= WGRAD_FIELD_MAX_U8 &&
           p.kd * p.kh * p.kw <= WGRAD_FIELD_MAX_U16 && p.cin <= WGRAD_FIELD_MAX_U16 && p.cout <= WGRAD_FIELD_MAX_U16;
}

/// Largest element count the 32-bit wgrad tile schedulers address.  The task space of a problem is
/// the count of (output channel, reduction position) pairs a task walk enumerates, so a problem
/// above this is refused rather than wrapped.
constexpr uint64_t WGRAD_MAX_ADDRESSED_ELEMENTS = 0xffffffffu;

/// True when a 2d wgrad problem describes a real convolution: every field that indexes a walk is at
/// least one, the padded image still contains the receptive field, and the declared gradOutput is
/// exactly the geometry the filter produces.  All intermediate maths is 64-bit, because
/// `(k - 1) * dilation` overflows uint32_t for the largest filter a caller may pass.
CATLASS_HOST_DEVICE constexpr bool Wgrad2dOutputShapeMatches(Conv2dWgradParams const& p)
{
    if (p.batch == 0u || p.cin == 0u || p.cout == 0u || p.hi == 0u || p.wi == 0u || p.ho == 0u || p.wo == 0u ||
        p.kh == 0u || p.kw == 0u || p.strideH == 0u || p.strideW == 0u || p.dilationH == 0u || p.dilationW == 0u) {
        return false;
    }
    uint64_t const kEffH = uint64_t(p.kh - 1u) * p.dilationH + 1u;
    uint64_t const kEffW = uint64_t(p.kw - 1u) * p.dilationW + 1u;
    uint64_t const hiPadded = uint64_t(p.hi) + p.padTop + p.padBottom;
    uint64_t const wiPadded = uint64_t(p.wi) + p.padLeft + p.padRight;
    if (hiPadded < kEffH || wiPadded < kEffW) {
        return false;
    }
    uint64_t const hoExpect = (hiPadded - kEffH) / p.strideH + 1u;
    uint64_t const woExpect = (wiPadded - kEffW) / p.strideW + 1u;
    // Divide the limit before multiplying spatial axes: even uint64_t cannot
    // hold the product of all unchecked uint32_t caller fields.
    if (uint64_t(p.batch) * p.cout > WGRAD_MAX_ADDRESSED_ELEMENTS / hoExpect / woExpect) {
        return false;
    }
    return p.ho == hoExpect && p.wo == woExpect;
}

/// Conv3d twin of Wgrad2dOutputShapeMatches, with the extra depth axis and depth pad pair.
CATLASS_HOST_DEVICE constexpr bool Wgrad3dOutputShapeMatches(Conv3dWgradParams const& p)
{
    if (p.batch == 0u || p.cin == 0u || p.cout == 0u || p.di == 0u || p.hi == 0u || p.wi == 0u || p.dout == 0u ||
        p.ho == 0u || p.wo == 0u || p.kd == 0u || p.kh == 0u || p.kw == 0u || p.strideD == 0u || p.strideH == 0u ||
        p.strideW == 0u || p.dilationD == 0u || p.dilationH == 0u || p.dilationW == 0u) {
        return false;
    }
    uint64_t const kEffD = uint64_t(p.kd - 1u) * p.dilationD + 1u;
    uint64_t const kEffH = uint64_t(p.kh - 1u) * p.dilationH + 1u;
    uint64_t const kEffW = uint64_t(p.kw - 1u) * p.dilationW + 1u;
    uint64_t const diPadded = uint64_t(p.di) + p.padFront + p.padBack;
    uint64_t const hiPadded = uint64_t(p.hi) + p.padTop + p.padBottom;
    uint64_t const wiPadded = uint64_t(p.wi) + p.padLeft + p.padRight;
    if (diPadded < kEffD || hiPadded < kEffH || wiPadded < kEffW) {
        return false;
    }
    uint64_t const doutExpect = (diPadded - kEffD) / p.strideD + 1u;
    uint64_t const hoExpect = (hiPadded - kEffH) / p.strideH + 1u;
    uint64_t const woExpect = (wiPadded - kEffW) / p.strideW + 1u;
    if (uint64_t(p.batch) * p.cout > WGRAD_MAX_ADDRESSED_ELEMENTS / doutExpect / hoExpect / woExpect) {
        return false;
    }
    return p.dout == doutExpect && p.ho == hoExpect && p.wo == woExpect;
}

/// Receptive rectangle of one reduction chunk, clipped to the image.
///
/// Both wgrad blocks cut the same rectangle: the wanted window is the chunk's output rectangle
/// expanded by the dilated filter and shifted by the pad, and the pads are the part of it that falls
/// outside the image.  The intersection runs in the signed domain because a chunk can start above the
/// image (start < 0) or lie entirely above it (end < 0), and narrowing such an end to uint32_t would
/// wrap it to a huge value and stage a huge window.
struct WgradWindowClip {
    uint32_t validHiStart;
    uint32_t validWiStart;
    uint32_t validRows;
    uint32_t validCols;
    /// Outside-of-image counts in the descriptor's order: left, right, top, bottom.
    uint8_t pads[4];
    bool empty;
};

CATLASS_HOST_DEVICE constexpr WgradWindowClip ClipWgradWindow(
    uint32_t rowBegin, uint32_t rows, uint32_t colBegin, uint32_t cols, uint32_t hi, uint32_t wi, uint32_t kh,
    uint32_t kw, uint32_t strideH, uint32_t strideW, uint32_t dilationH, uint32_t dilationW, uint32_t padTop,
    uint32_t padLeft)
{
    int64_t const hiWantedStart = int64_t(rowBegin) * strideH - padTop;
    int64_t const hiWantedEnd = int64_t(rowBegin + rows - 1) * strideH + int64_t(kh - 1) * dilationH + 1 - padTop;
    int64_t const wiWantedStart = int64_t(colBegin) * strideW - padLeft;
    int64_t const wiWantedEnd = int64_t(colBegin + cols - 1) * strideW + int64_t(kw - 1) * dilationW + 1 - padLeft;
    int64_t const hiStart = hiWantedStart < 0 ? 0 : hiWantedStart;
    int64_t const hiEnd = hiWantedEnd > int64_t(hi) ? int64_t(hi) : hiWantedEnd;
    int64_t const wiStart = wiWantedStart < 0 ? 0 : wiWantedStart;
    int64_t const wiEnd = wiWantedEnd > int64_t(wi) ? int64_t(wi) : wiWantedEnd;

    WgradWindowClip out{};
    out.validHiStart = static_cast<uint32_t>(hiStart);
    out.validWiStart = static_cast<uint32_t>(wiStart);
    out.validRows = hiEnd > hiStart ? static_cast<uint32_t>(hiEnd - hiStart) : 0u;
    out.validCols = wiEnd > wiStart ? static_cast<uint32_t>(wiEnd - wiStart) : 0u;
    out.pads[0] = static_cast<uint8_t>(wiWantedStart < 0 ? -wiWantedStart : 0);
    out.pads[1] = static_cast<uint8_t>(wiWantedEnd > int64_t(wi) ? wiWantedEnd - int64_t(wi) : 0);
    out.pads[2] = static_cast<uint8_t>(hiWantedStart < 0 ? -hiWantedStart : 0);
    out.pads[3] = static_cast<uint8_t>(hiWantedEnd > int64_t(hi) ? hiWantedEnd - int64_t(hi) : 0);
    out.empty = (out.validRows == 0u) || (out.validCols == 0u);
    return out;
}

} // namespace Catlass

#include <limits>
namespace Catlass::Conv::Detail::Conv3dDgradResources {
// Load3D spatial padding is encoded in one byte.
inline constexpr uint32_t MaxSpatialPadding = Conv3dLoad3dLimits::MAX_PADDING_HW;
CATLASS_HOST_DEVICE constexpr bool PackedWindowFits(
    uint32_t input, uint32_t output, uint32_t kernel, uint32_t stride, uint32_t dilation, uint32_t padding,
    uint32_t tile)
{
    if (!input || !output || !kernel || !stride || !dilation || !tile || input > INT32_MAX ||
        stride > Conv3dLoad3dLimits::MAX_STRIDE_HW || dilation > Conv3dLoad3dLimits::MAX_DILATION_HW ||
        padding > MaxSpatialPadding)
        return false;
    const uint64_t rows = tile < output ? tile : output;
    const uint64_t steps = (rows - 1) * stride;
    const uint64_t taps = uint64_t(kernel - 1) * dilation;
    // An empty input intersection uses the complete tile span as right padding.
    return taps <= MaxSpatialPadding && steps <= MaxSpatialPadding - taps;
}

template <class Integer>
CATLASS_HOST_DEVICE constexpr bool PositiveProductFits(const Integer* factors, uint32_t count, uint64_t limit)
{
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t factor = factors[i];
        if (!factor || factor > limit)
            return false;
        limit /= factor;
    }
    return true;
}

} // namespace Catlass::Conv::Detail::Conv3dDgradResources
namespace Catlass::Conv::Tile {
template <bool Tail>
struct Conv3dDgradBlockedUnpackRangeContract {
    static constexpr uint32_t C0 = 16;
    static constexpr uint32_t SpatialTile = 1024;
    static constexpr uint32_t UbBytes = SpatialTile * sizeof(uint16_t);
    static constexpr uint64_t ElementLimit = UINT32_MAX - (SpatialTile - 1);

    // Host precondition, deliberately conservative like the existing FP16 path.
    static constexpr bool Fits(uint64_t n, uint64_t c, uint64_t d, uint64_t h, uint64_t w)
    {
        if (!n || !c || !d || !h || !w || n > UINT32_MAX || c > UINT32_MAX || d > UINT32_MAX || h > UINT32_MAX ||
            w > UINT32_MAX || h > ElementLimit / w) {
            return false;
        }
        const uint64_t spatial = h * w;
        if ((spatial % C0 != 0) != Tail) {
            return false;
        }
        const uint64_t factors[] = {n, d, (c + C0 - 1) / C0, spatial, C0};
        return ::Catlass::Conv::Detail::Conv3dDgradResources::PositiveProductFits(factors, 5, ElementLimit);
    }
};
struct Conv3dDgradBlockedUnpackContract : Conv3dDgradBlockedUnpackRangeContract<false> {};
static_assert(Conv3dDgradBlockedUnpackContract::UbBytes == 2048);
static_assert(Conv3dDgradBlockedUnpackContract::SpatialTile % 16 == 0);
struct Conv3dDgradBlockedUnpackTailContract : Conv3dDgradBlockedUnpackRangeContract<true> {};

template <bool Tail>
struct DgradFixedPackContract {
    static constexpr uint32_t C0 = Conv3dDgradBlockedUnpackContract::C0;
    static constexpr uint32_t SpatialChunk = Conv3dDgradBlockedUnpackContract::SpatialTile;
    static constexpr uint32_t UbBytes = C0 * SpatialChunk * sizeof(uint16_t);

    static constexpr bool Fits(uint32_t batch, uint32_t channels, uint32_t depth, uint32_t height, uint32_t width)
    {
        if (batch != 1 || !channels || channels % C0 || !depth || !height || !width) {
            return false;
        }
        const uint64_t spatial = static_cast<uint64_t>(height) * width;
        if ((spatial % C0 != 0) != Tail) {
            return false;
        }
        constexpr uint64_t limit = std::numeric_limits<uint32_t>::max() - (SpatialChunk - 1);
        const uint32_t factors[] = {channels, depth, height, width};
        return ::Catlass::Conv::Detail::Conv3dDgradResources::PositiveProductFits(factors, 4, limit);
    }
};
struct Conv3dDgradFixedPack16Contract : DgradFixedPackContract<false> {};
struct Conv3dDgradFixedPack16TailContract : DgradFixedPackContract<true> {};
static_assert(Conv3dDgradFixedPack16Contract::UbBytes == 32768);
static_assert(Conv3dDgradFixedPack16TailContract::UbBytes == 32768);
static_assert(Conv3dDgradFixedPack16Contract::SpatialChunk / 16 <= 255);
static_assert(Conv3dDgradBlockedUnpackTailContract::UbBytes == 2048);
static_assert(Conv3dDgradBlockedUnpackTailContract::SpatialTile % 16 == 0);

// Destination fprop order: outputChannels is public Cin; inputChannels is public Cout.
template <uint32_t Kernel, uint32_t Chunk>
struct DgradFilterPackContract {
    static constexpr uint32_t C0 = 16;
    static constexpr uint32_t KernelArea = Kernel * Kernel;
    static constexpr uint32_t KernelVolume = KernelArea * Kernel;
    static constexpr uint32_t TileElements = C0 * C0;
    static constexpr uint32_t CoBlockChunk = Chunk;
    static constexpr uint32_t UbBytes = TileElements * sizeof(uint16_t);

    static constexpr bool Fits(
        uint32_t outputChannels, uint32_t inputChannels, uint32_t kernelD, uint32_t kernelH, uint32_t kernelW)
    {
        if constexpr (Kernel == 1) {
            if (kernelD != 1 || kernelH != 1 || kernelW != 1 || !outputChannels || !inputChannels ||
                outputChannels % 64 || inputChannels % 16) {
                return false;
            }
        } else {
            if (!outputChannels || !inputChannels || outputChannels % (Chunk * C0) || inputChannels % C0 ||
                kernelD != Kernel || kernelH != Kernel || kernelW != Kernel) {
                return false;
            }
        }
        constexpr uint64_t limit = std::numeric_limits<uint32_t>::max() - 1023ULL;
        if (static_cast<uint64_t>(outputChannels) * inputChannels > limit / KernelVolume) {
            return false;
        }
        if constexpr (Kernel == 3 && Chunk == 4) {
            return static_cast<uint64_t>(outputChannels - 64) * KernelVolume * sizeof(uint16_t) <=
                   std::numeric_limits<uint32_t>::max();
        }
        return true;
    }
};
struct Conv3dDgradFilterPack16Contract : DgradFilterPackContract<3, 4> {};
struct Conv3dDgradFilterPack16Chunk1Contract : DgradFilterPackContract<3, 1> {};
struct Conv3dDgradFilterPack16K1Contract : DgradFilterPackContract<1, 4> {};
static_assert(Conv3dDgradFilterPack16Contract::UbBytes == 512);
static_assert(Conv3dDgradFilterPack16Chunk1Contract::UbBytes == 512);
static_assert(Conv3dDgradFilterPack16K1Contract::UbBytes == 512);
} // namespace Catlass::Conv::Tile

namespace Catlass::Conv::Detail {
template <uint32_t ChannelBlock, uint32_t Chunk>
struct Conv3dDgradChannelPackContract {
    static constexpr uint32_t C0 = ChannelBlock;
    static constexpr uint32_t SpatialChunk = Chunk;
};

} // namespace Catlass::Conv::Detail

namespace Catlass::Conv::Detail::GenericDgrad {
struct AxisProblem {
    uint32_t input{0};
    uint32_t output{0};
    uint32_t kernel{0};
    uint32_t stride{0};
    uint32_t padding{0};
    uint32_t dilation{0};
};

struct TapAxis {
    uint32_t dyBegin{0};
    uint32_t count{0};
    uint32_t dxBegin{0};
    uint32_t dxStep{0};
};

// Divisor is positive. C++ signed division truncates negative values toward zero.
CATLASS_HOST_DEVICE constexpr int64_t CeilDivSigned(int64_t value, uint32_t divisor)
{
    return value >= 0 ? (value + divisor - 1) / divisor : value / divisor;
}

// The valid set is rectangular in dy coordinates, and a stride-spaced lattice
// in dx coordinates. Intersecting an output tile keeps temporary storage bounded.
CATLASS_HOST_DEVICE constexpr bool MakeTapAxis(
    const AxisProblem& a, uint32_t tap, uint32_t inputBegin, uint32_t inputCount, TapAxis* out)
{
    if (out == nullptr || a.input == 0 || a.output == 0 || a.kernel == 0 || a.stride == 0 || a.dilation == 0 ||
        tap >= a.kernel || inputBegin > a.input || inputCount > a.input - inputBegin) {
        return false;
    }
    const uint64_t offset = static_cast<uint64_t>(tap) * a.dilation;
    if (offset > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return false;
    }
    const int64_t bias = static_cast<int64_t>(a.padding) - static_cast<int64_t>(offset);
    const int64_t first = CeilDivSigned(inputBegin + bias, a.stride);
    const int64_t last = CeilDivSigned(static_cast<int64_t>(inputBegin) + inputCount + bias, a.stride);
    const int64_t begin = first < 0 ? 0 : (first > a.output ? a.output : first);
    const int64_t end = last < 0 ? 0 : (last > a.output ? a.output : last);
    TapAxis result{};
    result.dyBegin = static_cast<uint32_t>(begin);
    result.count = static_cast<uint32_t>(end - begin);
    result.dxStep = a.stride;
    if (result.count != 0) {
        const int64_t first = begin * a.stride - bias;
        if (first < inputBegin || first >= static_cast<int64_t>(inputBegin) + inputCount) {
            return false;
        }
        result.dxBegin = static_cast<uint32_t>(first);
    }
    *out = result;
    return true;
}

struct Geometry {
    AxisProblem axis[3];
    uint32_t batch, cin, cout;
};
struct WorkItem {
    uint32_t batch, ci, depth, row, column, channels, width;
};
inline constexpr uint32_t Width = 64, Channels = 16, Elements = Width * Channels;
} // namespace Catlass::Conv::Detail::GenericDgrad
namespace GenericDgrad {
// Preserve the existing query/workspace contract while the replacement keeps scratch in UB.
inline constexpr uint64_t kWorkspaceBytes = 128ull * 64 * 16 * 2 + 128ull * 16 * 128 * 2 + 130ull * 64 * 128 * 4;
} // namespace GenericDgrad

// Physical convolution buffer footprint shared by planning and Block allocation.
namespace Catlass::Conv::Detail::Conv3dDgradResources {
struct L1Footprint {
    uint64_t fmap, filter, bias;
    CATLASS_HOST_DEVICE constexpr uint64_t Bytes(uint64_t aStages = 1, uint64_t bStages = 1) const
    {
        return fmap * aStages + filter * bStages + bias;
    }
};

// This is the physical allocation used by the Block constructor. Ordinary
// dgrad Host plans call the same calculation after transforming the geometry.
CATLASS_HOST_DEVICE constexpr L1Footprint PackedL1(
    uint64_t m, uint64_t aDepth, uint64_t aChannels, uint64_t bDepth, uint64_t bChannels, uint64_t n,
    uint64_t inputHeight, uint64_t inputWidth, uint64_t outputWidth, uint64_t strideHeight, uint64_t effectiveHeight,
    uint64_t filterArea, uint64_t c0, uint64_t elementBytes, uint64_t biasBytes, bool compact)
{
    if (outputWidth == 0)
        return {~uint64_t(0), 0, 0};
    uint64_t height = (m / outputWidth + 1) * strideHeight + effectiveHeight;
    if (height > inputHeight)
        height = inputHeight;
    uint64_t filterK = bChannels * filterArea * c0;
    if (compact)
        filterK = (filterK + 15) / 16 * 16;
    return {
        aDepth * aChannels * height * inputWidth * c0 * elementBytes, bDepth * filterK * n * elementBytes,
        n * biasBytes};
}
} // namespace Catlass::Conv::Detail::Conv3dDgradResources

namespace Catlass::Conv::Detail::GeneralDgrad {
// Logical coordinates stay wide; each hardware transfer remains a bounded 16 x 16 tile.
struct Axis {
    uint64_t input, output, kernel, stride, padding, dilation, gcd, step, inverse;
};
struct Geometry {
    Axis axis[3];
    uint64_t batch, cin, cout, groups;
    bool transposed;
    uint32_t rowWidth{1};
    uint32_t reduction{16};
};
struct WorkItem {
    uint64_t batch, group, ciBegin, pixel;
    uint32_t ciCount;
    uint32_t width{1};
};
} // namespace Catlass::Conv::Detail::GeneralDgrad

namespace Catlass::Conv {
/// NCDHW/OIDHW geometry. NCHW/OIHW use an identity depth axis.
struct DgradProblem {
    struct Axis {
        uint64_t input{1}, output{1}, kernel{1}, stride{1}, dilation{1};
        uint64_t padding{0}, paddingAfter{0};
    };
    uint64_t batch{1}, cin{1}, cout{1}, groups{1};
    Axis axis[3];
    /// Shape and address bounds of the fixed Gather implementation.
    static bool CanImplement(const DgradProblem& p)
    {
        if (!p.batch || !p.cin || !p.cout || !p.groups || p.batch > INT32_MAX || p.cin > INT32_MAX ||
            p.cout > INT32_MAX || p.groups > INT32_MAX || p.cin % p.groups || p.cout % p.groups)
            return false;
        uint64_t spatial = 1, output = 1, taps = 1;
        for (auto const& a : p.axis) {
            if (!a.input || !a.output || !a.kernel || !a.stride || !a.dilation || a.input > INT32_MAX ||
                a.output > INT32_MAX || a.kernel > INT32_MAX || a.stride > INT32_MAX || a.dilation > INT32_MAX ||
                a.padding > INT32_MAX || a.paddingAfter > INT32_MAX)
                return false;
            const int64_t numerator = int64_t(a.input) + int64_t(a.padding) + int64_t(a.paddingAfter) -
                                      int64_t(a.dilation) * int64_t(a.kernel - 1) - 1;
            if (numerator < 0 || numerator / a.stride + 1 != a.output)
                return false;
            if (spatial > UINT32_MAX / a.input || output > UINT32_MAX / a.output || taps > UINT32_MAX / a.kernel)
                return false;
            spatial *= a.input;
            output *= a.output;
            taps *= a.kernel;
        }
        const uint64_t limit = INT64_MAX / 2;
        return p.batch <= limit / p.cout / output && p.cout <= limit / (p.cin / p.groups) / taps &&
               p.batch <= limit / p.cin / spatial;
    }
};
} // namespace Catlass::Conv

#endif // CATLASS_CONV_COORD_HPP
