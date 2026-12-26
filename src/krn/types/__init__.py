from krn.frontend import memory as _memory

from ..quantization import MXFP4 as MXFP4
from ..quantization import MXFP6 as MXFP6
from ..quantization import MXFP8 as MXFP8
from ..quantization import NVFP4 as NVFP4
from ..quantization import BlockFormat as BlockFormat
from .classes import Class as Class
from .classes import finite as finite
from .classes import inf as inf
from .classes import nan as nan
from .classes import negative as negative
from .classes import normal as normal
from .classes import positive as positive
from .classes import quiet as quiet
from .classes import signaling as signaling
from .classes import subnormal as subnormal
from .classes import zero as zero
from .info import FloatInfo as FloatInfo
from .info import IntInfo as IntInfo
from .info import info as info
from .method import Method as Method
from .numbers.floating import FloatingPoint as FloatingPoint
from .numbers.floating import acc as acc
from .numbers.floating import bf16 as bf16
from .numbers.floating import bf16x2 as bf16x2
from .numbers.floating import c8 as c8
from .numbers.floating import c16 as c16
from .numbers.floating import c32 as c32
from .numbers.floating import c64 as c64
from .numbers.floating import c128 as c128
from .numbers.floating import cfp as cfp
from .numbers.floating import e8m0 as e8m0
from .numbers.floating import f3e1m1 as f3e1m1
from .numbers.floating import f4e1m2 as f4e1m2
from .numbers.floating import f4e2m1 as f4e2m1
from .numbers.floating import f4e2m1x2 as f4e2m1x2
from .numbers.floating import f5e1m3 as f5e1m3
from .numbers.floating import f5e2m2 as f5e2m2
from .numbers.floating import f5e3m1 as f5e3m1
from .numbers.floating import f6e2m3 as f6e2m3
from .numbers.floating import f6e3m2 as f6e3m2
from .numbers.floating import f6e4m1 as f6e4m1
from .numbers.floating import f7e2m4 as f7e2m4
from .numbers.floating import f7e3m3 as f7e3m3
from .numbers.floating import f7e4m2 as f7e4m2
from .numbers.floating import f7e5m1 as f7e5m1
from .numbers.floating import f8e3m4 as f8e3m4
from .numbers.floating import f8e4m3fn as f8e4m3fn
from .numbers.floating import f8e4m3fnuz as f8e4m3fnuz
from .numbers.floating import f8e5m2 as f8e5m2
from .numbers.floating import f8e5m2fnuz as f8e5m2fnuz
from .numbers.floating import f16 as f16
from .numbers.floating import f16x2 as f16x2
from .numbers.floating import f32 as f32
from .numbers.floating import f64 as f64
from .numbers.floating import f128 as f128
from .numbers.floating import fn as fn
from .numbers.floating import fnu as fnu
from .numbers.floating import fnuz as fnuz
from .numbers.floating import fp as fp
from .numbers.floating import ieee as ieee
from .numbers.floating import name_of as name_of
from .numbers.floating import nonan as nonan
from .numbers.integer import Idx as Idx
from .numbers.integer import Integer as Integer
from .numbers.integer import Packed as Packed
from .numbers.integer import i1 as i1
from .numbers.integer import i2 as i2
from .numbers.integer import i3 as i3
from .numbers.integer import i4 as i4
from .numbers.integer import i5 as i5
from .numbers.integer import i6 as i6
from .numbers.integer import i7 as i7
from .numbers.integer import i8 as i8
from .numbers.integer import i8x4 as i8x4
from .numbers.integer import i16 as i16
from .numbers.integer import i16x2 as i16x2
from .numbers.integer import i32 as i32
from .numbers.integer import i64 as i64
from .numbers.integer import sint as sint
from .numbers.integer import u1 as u1
from .numbers.integer import u2 as u2
from .numbers.integer import u3 as u3
from .numbers.integer import u4 as u4
from .numbers.integer import u5 as u5
from .numbers.integer import u6 as u6
from .numbers.integer import u7 as u7
from .numbers.integer import u8 as u8
from .numbers.integer import u8x4 as u8x4
from .numbers.integer import u16 as u16
from .numbers.integer import u16x2 as u16x2
from .numbers.integer import u32 as u32
from .numbers.integer import u64 as u64
from .numbers.integer import uint as uint
from .numbers.rational import frac as frac
from .numbers.rational import q16 as q16
from .numbers.rational import q32 as q32
from .numbers.rational import q64 as q64
from .numbers.rational import q128 as q128
from .numbers.scalar import L as L
from .numbers.scalar import Ordered as Ordered
from .numbers.scalar import Scalar as Scalar
from .rounding import Rounding as Rounding
from .rounding import ra as ra
from .rounding import rd as rd
from .rounding import rn as rn
from .rounding import ru as ru
from .rounding import rz as rz

name = name_of
Float = FloatingPoint

ℕ = uint
ℤ = Integer
ℝ = Ordered
ℚ = frac
ℂ = ℝ | cfp
𝔹 = u1


type vf16 = _memory.Vector[f16]
type vbf16 = _memory.Vector[bf16]
type vf32 = _memory.Vector[f32]
type vf64 = _memory.Vector[f64]
type vf8e4m3fn = _memory.Vector[f8e4m3fn]
type vf4e2m1 = _memory.Vector[f4e2m1]
type vq64 = _memory.Vector[q64]
type vc32 = _memory.Vector[c32]
type vc64 = _memory.Vector[c64]
type vc128 = _memory.Vector[c128]
type vu1 = _memory.Vector[u1]
type vu8 = _memory.Vector[u8]
type vu16 = _memory.Vector[u16]
type vu32 = _memory.Vector[u32]
type vu64 = _memory.Vector[u64]
type vi4 = _memory.Vector[i4]
type vi8 = _memory.Vector[i8]
type vi32 = _memory.Vector[i32]
type vi64 = _memory.Vector[i64]
type mf16 = _memory.Matrix[f16]
type mbf16 = _memory.Matrix[bf16]
type mf32 = _memory.Matrix[f32]
type mf64 = _memory.Matrix[f64]
type mf8e4m3fn = _memory.Matrix[f8e4m3fn]
type mf4e2m1 = _memory.Matrix[f4e2m1]
type me8m0 = _memory.Matrix[e8m0]
type mu4 = _memory.Matrix[u4]
type mu8 = _memory.Matrix[u8]
type mu32 = _memory.Matrix[u32]
type mi8 = _memory.Matrix[i8]
type mi32 = _memory.Matrix[i32]
type mi64 = _memory.Matrix[i64]
