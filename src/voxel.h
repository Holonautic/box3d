// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#pragma once

#include "arena_allocator.h"
#include "core.h"
#include "ctz.h"
#include "platform.h"

#include "box3d/collision.h"
#include "box3d/math_functions.h"
#include "box3d/types.h"

#include <stdbool.h>
#include <stdint.h>

typedef struct b3Contact b3Contact;
typedef struct b3Shape b3Shape;
typedef struct b3World b3World;

// Face codes match b3VoxelData_GetExposedFaces bit positions:
// 0: +X, 1: -X, 2: +Y, 3: -Y, 4: +Z, 5: -Z, 6: convex edge, 7: convex corner / interior.
enum b3VoxelFaceCode
{
	b3_voxelFacePosX = 0,
	b3_voxelFaceNegX = 1,
	b3_voxelFacePosY = 2,
	b3_voxelFaceNegY = 3,
	b3_voxelFacePosZ = 4,
	b3_voxelFaceNegZ = 5,
	b3_voxelFaceConvexEdge = 6,
	b3_voxelFaceCornerOrInterior = 7,
};

static inline int b3VoxelFaceCodeFromNormal( b3Vec3 n )
{
	if ( n.x >= 0.999f ) return b3_voxelFacePosX;
	if ( n.x <= -0.999f ) return b3_voxelFaceNegX;
	if ( n.y >= 0.999f ) return b3_voxelFacePosY;
	if ( n.y <= -0.999f ) return b3_voxelFaceNegY;
	if ( n.z >= 0.999f ) return b3_voxelFacePosZ;
	if ( n.z <= -0.999f ) return b3_voxelFaceNegZ;
	int axes = ( b3AbsFloat( n.x ) > 1.0e-3f ) + ( b3AbsFloat( n.y ) > 1.0e-3f ) + ( b3AbsFloat( n.z ) > 1.0e-3f );
	return axes >= 3 ? b3_voxelFaceCornerOrInterior : b3_voxelFaceConvexEdge;
}

#define B3_VOXEL_MASK_POS_X 0x01u
#define B3_VOXEL_MASK_NEG_X 0x02u
#define B3_VOXEL_MASK_POS_Y 0x04u
#define B3_VOXEL_MASK_NEG_Y 0x08u
#define B3_VOXEL_MASK_POS_Z 0x10u
#define B3_VOXEL_MASK_NEG_Z 0x20u

static const b3Vec3 b3_voxelFaceNormals[6] = {
	{ 1.0f, 0.0f, 0.0f },  // +X
	{ -1.0f, 0.0f, 0.0f }, // -X
	{ 0.0f, 1.0f, 0.0f },  // +Y
	{ 0.0f, -1.0f, 0.0f }, // -Y
	{ 0.0f, 0.0f, 1.0f },  // +Z
	{ 0.0f, 0.0f, -1.0f }, // -Z
};

static inline int b3VoxelFloorDiv8( int v )
{
	return v >= 0 ? ( v >> 3 ) : -( ( ( -v ) + 7 ) >> 3 );
}

static inline int b3VoxelDirIndex( const b3VoxelData* data, int bx, int by, int bz )
{
	return ( bz + 1 ) * data->dirStrideZ + ( by + 1 ) * data->dirStrideY + ( bx + 1 );
}

static inline int b3VoxelBrickBitIndex( const b3VoxelData* data, int bx, int by, int bz )
{
	return ( bz * data->brickCountY + by ) * data->brickCountX + bx;
}

static inline bool b3VoxelBitTest( const uint64_t* bits, int index )
{
	return ( ( bits[index >> 6] >> ( index & 63 ) ) & 1ULL ) != 0ULL;
}

static inline void b3VoxelBitSet( uint64_t* bits, int index )
{
	bits[index >> 6] |= 1ULL << ( index & 63 );
}

static inline void b3VoxelBitClear( uint64_t* bits, int index )
{
	bits[index >> 6] &= ~( 1ULL << ( index & 63 ) );
}

// Fast conservative occupancy test over a local-space query AABB using a brick bitmask.
static inline bool b3VoxelHasMaskInBox( const b3VoxelData* data, const uint64_t* mask, b3AABB qBox )
{
	if ( data == NULL || data->solidCellCount <= 0 || !b3AABB_Overlaps( qBox, data->tightLocalAABB ) )
	{
		return false;
	}

	float invH = data->invCellSize;
	int cx0 = (int)floorf( ( qBox.lowerBound.x - data->origin.x ) * invH );
	int cy0 = (int)floorf( ( qBox.lowerBound.y - data->origin.y ) * invH );
	int cz0 = (int)floorf( ( qBox.lowerBound.z - data->origin.z ) * invH );
	int cx1 = (int)floorf( ( qBox.upperBound.x - data->origin.x ) * invH );
	int cy1 = (int)floorf( ( qBox.upperBound.y - data->origin.y ) * invH );
	int cz1 = (int)floorf( ( qBox.upperBound.z - data->origin.z ) * invH );
	if ( cx1 < 0 || cy1 < 0 || cz1 < 0 || cx0 >= data->cellCountX || cy0 >= data->cellCountY || cz0 >= data->cellCountZ )
	{
		return false;
	}

	int bx0 = b3MaxInt( 0, cx0 ) >> 3;
	int by0 = b3MaxInt( 0, cy0 ) >> 3;
	int bz0 = b3MaxInt( 0, cz0 ) >> 3;
	int bx1 = b3MinInt( data->cellCountX - 1, cx1 ) >> 3;
	int by1 = b3MinInt( data->cellCountY - 1, cy1 ) >> 3;
	int bz1 = b3MinInt( data->cellCountZ - 1, cz1 ) >> 3;

	if ( data->brickCountX == 8 && data->brickCountY == 8 )
	{
		uint8_t xRow = (uint8_t)( ( ( 1u << ( bx1 - bx0 + 1 ) ) - 1u ) << bx0 );
		uint64_t xyMask = 0x0101010101010101ULL * (uint64_t)xRow;
		int ySpan = by1 - by0 + 1;
		uint64_t yMask = ( ySpan == 8 ) ? ~0ULL : ( ( ( 1ULL << ( ySpan << 3 ) ) - 1ULL ) << ( by0 << 3 ) );
		xyMask &= yMask;
		uint64_t hit = 0ULL;
		for ( int bz = bz0; bz <= bz1; ++bz )
		{
			hit |= mask[bz] & xyMask;
		}
		return hit != 0ULL;
	}

	if ( data->maskWordCount == 1 )
	{
		int xSpan = bx1 - bx0 + 1;
		uint64_t xMask = ( xSpan == 64 ) ? ~0ULL : ( ( ( 1ULL << xSpan ) - 1ULL ) << bx0 );
		uint64_t hit = 0ULL;
		uint64_t w = mask[0];
		for ( int bz = bz0; bz <= bz1; ++bz )
		{
			int zBase = bz * data->brickCountY;
			for ( int by = by0; by <= by1; ++by )
			{
				int shift = ( zBase + by ) * data->brickCountX;
				hit |= w & ( xMask << shift );
			}
		}
		return hit != 0ULL;
	}

	for ( int bz = bz0; bz <= bz1; ++bz )
	{
		for ( int by = by0; by <= by1; ++by )
		{
			int rowBase = ( bz * data->brickCountY + by ) * data->brickCountX;
			for ( int bx = bx0; bx <= bx1; ++bx )
			{
				if ( b3VoxelBitTest( mask, rowBase + bx ) )
				{
					return true;
				}
			}
		}
	}
	return false;
}

// Fast conservative solid-occupancy test over a local-space query AABB using solidBricks.
static inline bool b3VoxelHasSolidInBox( const b3VoxelData* data, b3AABB qBox )
{
	return data != NULL && b3VoxelHasMaskInBox( data, data->solidBricks, qBox );
}

// Fast conservative surface-occupancy test over a local-space query AABB using surfaceBricks
// (falling back to solidBricks when surfaceBrickCount == 0 so closed solid shapes remain escapable).
static inline bool b3VoxelHasSurfaceInBox( const b3VoxelData* data, b3AABB qBox )
{
	if ( data == NULL )
	{
		return false;
	}
	const uint64_t* mask = data->surfaceBrickCount > 0 ? data->surfaceBricks : data->solidBricks;
	return b3VoxelHasMaskInBox( data, mask, qBox );
}

// Read any cell in [-1..=cellCount] branchlessly through the padded directory.
static inline bool b3VoxelGetCellHalo( const b3VoxelData* data, int x, int y, int z )
{
	if ( x < -1 || x > data->cellCountX || y < -1 || y > data->cellCountY || z < -1 || z > data->cellCountZ )
	{
		return false;
	}

	int bx = b3VoxelFloorDiv8( x );
	int by = b3VoxelFloorDiv8( y );
	int bz = b3VoxelFloorDiv8( z );
	int lx = x - bx * 8;
	int ly = y - by * 8;
	int lz = z - bz * 8;

	uint16_t idx = data->directory[b3VoxelDirIndex( data, bx, by, bz )];
	return ( ( data->bricks[idx].words[lz] >> ( ( ly << 3 ) | lx ) ) & 1ULL ) != 0ULL;
}

// Read an interior cell [0..cellCount) only.
static inline bool b3VoxelGetCellInterior( const b3VoxelData* data, int x, int y, int z )
{
	if ( (unsigned)x >= (unsigned)data->cellCountX || (unsigned)y >= (unsigned)data->cellCountY ||
		 (unsigned)z >= (unsigned)data->cellCountZ )
	{
		return false;
	}

	int bx = x >> 3;
	int by = y >> 3;
	int bz = z >> 3;
	int lx = x & 7;
	int ly = y & 7;
	int lz = z & 7;

	uint16_t idx = data->directory[b3VoxelDirIndex( data, bx, by, bz )];
	return ( ( data->bricks[idx].words[lz] >> ( ( ly << 3 ) | lx ) ) & 1ULL ) != 0ULL;
}

// Single-pass contact candidate check over qBox: tests surfaceBricks and solidBricks together
// in one loop, falling back to an interior center-cell check only when !surfHit && solidHit
// (zero directory/brick reads in open air; never treats adjacent halo cells as embedded).
static inline bool b3VoxelHasContactCandidateInBox( const b3VoxelData* data, b3AABB qBox, bool* outHasSolid )
{
	if ( outHasSolid != NULL )
	{
		*outHasSolid = false;
	}
	if ( data == NULL || data->solidCellCount <= 0 || !b3AABB_Overlaps( qBox, data->tightLocalAABB ) )
	{
		return false;
	}
	if ( data->surfaceBrickCount == 0 )
	{
		bool hit = b3VoxelHasMaskInBox( data, data->solidBricks, qBox );
		if ( outHasSolid != NULL )
		{
			*outHasSolid = hit;
		}
		return hit;
	}

	float invH = data->invCellSize;
	int cx0 = (int)floorf( ( qBox.lowerBound.x - data->origin.x ) * invH );
	int cy0 = (int)floorf( ( qBox.lowerBound.y - data->origin.y ) * invH );
	int cz0 = (int)floorf( ( qBox.lowerBound.z - data->origin.z ) * invH );
	int cx1 = (int)floorf( ( qBox.upperBound.x - data->origin.x ) * invH );
	int cy1 = (int)floorf( ( qBox.upperBound.y - data->origin.y ) * invH );
	int cz1 = (int)floorf( ( qBox.upperBound.z - data->origin.z ) * invH );
	if ( cx1 < 0 || cy1 < 0 || cz1 < 0 || cx0 >= data->cellCountX || cy0 >= data->cellCountY || cz0 >= data->cellCountZ )
	{
		return false;
	}

	int bx0 = b3MaxInt( 0, cx0 ) >> 3;
	int by0 = b3MaxInt( 0, cy0 ) >> 3;
	int bz0 = b3MaxInt( 0, cz0 ) >> 3;
	int bx1 = b3MinInt( data->cellCountX - 1, cx1 ) >> 3;
	int by1 = b3MinInt( data->cellCountY - 1, cy1 ) >> 3;
	int bz1 = b3MinInt( data->cellCountZ - 1, cz1 ) >> 3;

	uint64_t surfHit = 0ULL;
	uint64_t solidHit = 0ULL;
	if ( data->brickCountX == 8 && data->brickCountY == 8 )
	{
		uint8_t xRow = (uint8_t)( ( ( 1u << ( bx1 - bx0 + 1 ) ) - 1u ) << bx0 );
		uint64_t xyMask = 0x0101010101010101ULL * (uint64_t)xRow;
		int ySpan = by1 - by0 + 1;
		uint64_t yMask = ( ySpan == 8 ) ? ~0ULL : ( ( ( 1ULL << ( ySpan << 3 ) ) - 1ULL ) << ( by0 << 3 ) );
		xyMask &= yMask;
		for ( int bz = bz0; bz <= bz1; ++bz )
		{
			surfHit |= data->surfaceBricks[bz] & xyMask;
			solidHit |= data->solidBricks[bz] & xyMask;
		}
	}
	else if ( data->maskWordCount == 1 )
	{
		int xSpan = bx1 - bx0 + 1;
		uint64_t xMask = ( xSpan == 64 ) ? ~0ULL : ( ( ( 1ULL << xSpan ) - 1ULL ) << bx0 );
		uint64_t surfW = data->surfaceBricks[0];
		uint64_t solidW = data->solidBricks[0];
		for ( int bz = bz0; bz <= bz1; ++bz )
		{
			int zBase = bz * data->brickCountY;
			for ( int by = by0; by <= by1; ++by )
			{
				uint64_t rowMask = xMask << ( ( zBase + by ) * data->brickCountX );
				surfHit |= surfW & rowMask;
				solidHit |= solidW & rowMask;
			}
		}
	}
	else
	{
		for ( int bz = bz0; bz <= bz1 && surfHit == 0ULL; ++bz )
		{
			for ( int by = by0; by <= by1 && surfHit == 0ULL; ++by )
			{
				int rowBase = ( bz * data->brickCountY + by ) * data->brickCountX;
				for ( int bx = bx0; bx <= bx1; ++bx )
				{
					int bit = rowBase + bx;
					if ( b3VoxelBitTest( data->surfaceBricks, bit ) )
					{
						surfHit = 1ULL;
						break;
					}
					if ( b3VoxelBitTest( data->solidBricks, bit ) )
					{
						solidHit = 1ULL;
					}
				}
			}
		}
	}

	if ( outHasSolid != NULL )
	{
		*outHasSolid = ( solidHit != 0ULL );
	}
	if ( surfHit != 0ULL )
	{
		return true;
	}
	if ( solidHit == 0ULL )
	{
		return false;
	}
	b3Vec3 c = b3AABB_Center( qBox );
	int ccx = (int)floorf( ( c.x - data->origin.x ) * invH );
	int ccy = (int)floorf( ( c.y - data->origin.y ) * invH );
	int ccz = (int)floorf( ( c.z - data->origin.z ) * invH );
	return b3VoxelGetCellInterior( data, ccx, ccy, ccz );
}

static inline bool b3VoxelCapsuleEndpointsInterior( const b3VoxelData* data, const b3Capsule* cap, b3Transform xfBtoA )
{
	float invH = data->invCellSize;
	b3Vec3 c1 = b3TransformPoint( xfBtoA, cap->center1 );
	b3Vec3 c2 = b3TransformPoint( xfBtoA, cap->center2 );
	return b3VoxelGetCellInterior( data,
								   (int)floorf( ( c1.x - data->origin.x ) * invH ),
								   (int)floorf( ( c1.y - data->origin.y ) * invH ),
								   (int)floorf( ( c1.z - data->origin.z ) * invH ) ) ||
		   b3VoxelGetCellInterior( data,
								   (int)floorf( ( c2.x - data->origin.x ) * invH ),
								   (int)floorf( ( c2.y - data->origin.y ) * invH ),
								   (int)floorf( ( c2.z - data->origin.z ) * invH ) );
}

// Mask of valid interior cells on XY slice lz inside brick (bx, by, bz).
static inline uint64_t b3VoxelInteriorSliceMask( const b3VoxelData* data, int bx, int by, int bz, int lz )
{
	int z = bz * 8 + lz;
	if ( z < 0 || z >= data->cellCountZ )
	{
		return 0ULL;
	}

	int rx = data->cellCountX - bx * 8;
	int ry = data->cellCountY - by * 8;
	if ( rx >= 8 && ry >= 8 )
	{
		return ~0ULL;
	}
	if ( rx <= 0 || ry <= 0 )
	{
		return 0ULL;
	}

	uint8_t rowMask = rx >= 8 ? 0xFFu : (uint8_t)( ( 1u << rx ) - 1u );
	uint64_t sliceMask = 0x0101010101010101ULL * (uint64_t)rowMask;
	if ( ry < 8 )
	{
		sliceMask &= ( 1ULL << ( ry << 3 ) ) - 1ULL;
	}
	return sliceMask;
}

// Compute 6-direction exposed face masks for all 64 voxels in slice lz of brick (bx, by, bz)
// using 6 neighbor bricks (all guaranteed valid via bricks[0]=EMPTY, bricks[1]=FULL).
static inline void b3VoxelSliceExposedMasks( const b3VoxelBrick* cur, const b3VoxelBrick* px, const b3VoxelBrick* nx,
											 const b3VoxelBrick* py, const b3VoxelBrick* ny, const b3VoxelBrick* pz,
											 const b3VoxelBrick* nz, int lz, uint64_t interiorMask, uint64_t outFaces[6] )
{
	uint64_t raw = cur->words[lz];
	uint64_t c = raw & interiorMask;
	if ( c == 0ULL )
	{
		outFaces[0] = 0ULL;
		outFaces[1] = 0ULL;
		outFaces[2] = 0ULL;
		outFaces[3] = 0ULL;
		outFaces[4] = 0ULL;
		outFaces[5] = 0ULL;
		return;
	}

	uint64_t n_px = ( ( raw & 0xFEFEFEFEFEFEFEFEULL ) >> 1 ) | ( ( px->words[lz] & 0x0101010101010101ULL ) << 7 );
	uint64_t n_nx = ( ( raw & 0x7F7F7F7F7F7F7F7FULL ) << 1 ) | ( ( nx->words[lz] & 0x8080808080808080ULL ) >> 7 );
	uint64_t n_py = ( raw >> 8 ) | ( ( py->words[lz] & 0x00000000000000FFULL ) << 56 );
	uint64_t n_ny = ( raw << 8 ) | ( ( ny->words[lz] & 0xFF00000000000000ULL ) >> 56 );
	uint64_t n_pz = ( lz < 7 ) ? cur->words[lz + 1] : pz->words[0];
	uint64_t n_nz = ( lz > 0 ) ? cur->words[lz - 1] : nz->words[7];

	outFaces[0] = c & ~n_px;
	outFaces[1] = c & ~n_nx;
	outFaces[2] = c & ~n_py;
	outFaces[3] = c & ~n_ny;
	outFaces[4] = c & ~n_pz;
	outFaces[5] = c & ~n_nz;
}

static inline uint64_t b3VoxelSliceAnyExposed( const b3VoxelBrick* cur, const b3VoxelBrick* px, const b3VoxelBrick* nx,
											   const b3VoxelBrick* py, const b3VoxelBrick* ny, const b3VoxelBrick* pz,
											   const b3VoxelBrick* nz, int lz, uint64_t interiorMask )
{
	uint64_t raw = cur->words[lz];
	uint64_t c = raw & interiorMask;
	if ( c == 0ULL )
	{
		return 0ULL;
	}

	uint64_t n_px = ( ( raw & 0xFEFEFEFEFEFEFEFEULL ) >> 1 ) | ( ( px->words[lz] & 0x0101010101010101ULL ) << 7 );
	uint64_t n_nx = ( ( raw & 0x7F7F7F7F7F7F7F7FULL ) << 1 ) | ( ( nx->words[lz] & 0x8080808080808080ULL ) >> 7 );
	uint64_t n_py = ( raw >> 8 ) | ( ( py->words[lz] & 0x00000000000000FFULL ) << 56 );
	uint64_t n_ny = ( raw << 8 ) | ( ( ny->words[lz] & 0xFF00000000000000ULL ) >> 56 );
	uint64_t n_pz = ( lz < 7 ) ? cur->words[lz + 1] : pz->words[0];
	uint64_t n_nz = ( lz > 0 ) ? cur->words[lz - 1] : nz->words[7];

	return c & ~( n_px & n_nx & n_py & n_ny & n_pz & n_nz );
}

// Compute exposed face bits for a single interior cell using the 1-cell halo.
static inline uint8_t b3VoxelCellExposedMaskFast( const b3VoxelData* data, int x, int y, int z )
{
	uint8_t mask = 0u;
	if ( !b3VoxelGetCellHalo( data, x + 1, y, z ) )
	{
		mask |= B3_VOXEL_MASK_POS_X;
	}
	if ( !b3VoxelGetCellHalo( data, x - 1, y, z ) )
	{
		mask |= B3_VOXEL_MASK_NEG_X;
	}
	if ( !b3VoxelGetCellHalo( data, x, y + 1, z ) )
	{
		mask |= B3_VOXEL_MASK_POS_Y;
	}
	if ( !b3VoxelGetCellHalo( data, x, y - 1, z ) )
	{
		mask |= B3_VOXEL_MASK_NEG_Y;
	}
	if ( !b3VoxelGetCellHalo( data, x, y, z + 1 ) )
	{
		mask |= B3_VOXEL_MASK_POS_Z;
	}
	if ( !b3VoxelGetCellHalo( data, x, y, z - 1 ) )
	{
		mask |= B3_VOXEL_MASK_NEG_Z;
	}
	return mask;
}

static inline uint8_t b3VoxelGetBrickMaterial( const b3VoxelData* data, int dirIdx )
{
	return data->brickMaterials != NULL ? data->brickMaterials[dirIdx] : 0u;
}

// Bit-parallel tile mask builder for one face direction (wAxis, wSign) on slice w over
// [uTile, uTile+uLen) x [vTile, vTile+vLen) (<= 32x32). Skips air/buried bricks via surfaceBricks
// and computes exposed face bits directly from 64-bit brick words (zero per-cell GetCell calls).
static inline bool b3VoxelFillFaceTileMask( const b3VoxelData* data, int wAxis, int wSign, int uAxis, int vAxis,
											int w, int uTile, int uLen, int vTile, int vLen, uint32_t mask[32] )
{
	for ( int i = 0; i < vLen; ++i )
	{
		mask[i] = 0u;
	}
	bool any = false;
	int uEnd = uTile + uLen - 1;
	int vEnd = vTile + vLen - 1;
	int bw = w >> 3;
	int lw = w & 7;
	int bu0 = uTile >> 3, bu1 = uEnd >> 3;
	int bv0 = vTile >> 3, bv1 = vEnd >> 3;
	int bCountX = data->brickCountX;
	int strideY = data->dirStrideY;
	int strideZ = data->dirStrideZ;
	const uint16_t* dir = data->directory;
	const uint64_t* surf = data->surfaceBricks;
	const b3VoxelBrick* bricks = data->bricks;

	if ( wAxis == 1 )
	{
		// +Y / -Y: u = X, v = Z.
		int nbw = bw + ( ( lw == 7 && wSign > 0 ) ? 1 : ( ( lw == 0 && wSign < 0 ) ? -1 : 0 ) );
		bool sameBrick = ( nbw == bw );
		int nlw = sameBrick ? ( lw + wSign ) : ( wSign > 0 ? 0 : 7 );
		int shiftC = lw << 3;
		int shiftN = nlw << 3;

		for ( int bv = bv0; bv <= bv1; ++bv )
		{
			int oz = bv << 3;
			int lv0 = b3MaxInt( 0, vTile - oz );
			int lv1 = b3MinInt( 7, vEnd - oz );
			for ( int bu = bu0; bu <= bu1; ++bu )
			{
				int bBit = ( bv * data->brickCountY + bw ) * bCountX + bu;
				if ( !b3VoxelBitTest( surf, bBit ) )
				{
					continue;
				}
				int dIdx = ( bv + 1 ) * strideZ + ( bw + 1 ) * strideY + ( bu + 1 );
				const b3VoxelBrick* cur = bricks + dir[dIdx];
				const b3VoxelBrick* nbr = sameBrick ? cur : ( bricks + dir[dIdx + wSign * strideY] );
				int ox = bu << 3;
				int lu0 = b3MaxInt( 0, uTile - ox );
				int lu1 = b3MinInt( 7, uEnd - ox );
				int rx = data->cellCountX - ox;
				if ( rx <= 0 ) continue;
				if ( lu1 >= rx ) lu1 = rx - 1;
				if ( lu0 > lu1 ) continue;
				uint8_t uWinMask = (uint8_t)( ( ( 1u << ( lu1 - lu0 + 1 ) ) - 1u ) << lu0 );
				int destShift = ox - uTile;

				for ( int lv = lv0; lv <= lv1; ++lv )
				{
					int gz = oz + lv;
					if ( gz >= data->cellCountZ ) break;
					uint8_t cRow = (uint8_t)( ( cur->words[lv] >> shiftC ) & 0xFFULL );
					uint8_t nRow = (uint8_t)( ( nbr->words[lv] >> shiftN ) & 0xFFULL );
					uint8_t fRow = (uint8_t)( ( cRow & ~nRow ) & uWinMask );
					if ( fRow != 0u )
					{
						uint32_t shifted = destShift >= 0 ? ( (uint32_t)fRow << destShift ) : ( (uint32_t)fRow >> ( -destShift ) );
						mask[gz - vTile] |= shifted;
						any = true;
					}
				}
			}
		}
		return any;
	}

	if ( wAxis == 2 )
	{
		// +Z / -Z: u = X, v = Y.
		int nbw = bw + ( ( lw == 7 && wSign > 0 ) ? 1 : ( ( lw == 0 && wSign < 0 ) ? -1 : 0 ) );
		bool sameBrick = ( nbw == bw );
		int nlw = sameBrick ? ( lw + wSign ) : ( wSign > 0 ? 0 : 7 );

		for ( int bv = bv0; bv <= bv1; ++bv )
		{
			int oy = bv << 3;
			int lv0 = b3MaxInt( 0, vTile - oy );
			int lv1 = b3MinInt( 7, vEnd - oy );
			for ( int bu = bu0; bu <= bu1; ++bu )
			{
				int bBit = ( bw * data->brickCountY + bv ) * bCountX + bu;
				if ( !b3VoxelBitTest( surf, bBit ) )
				{
					continue;
				}
				int dIdx = ( bw + 1 ) * strideZ + ( bv + 1 ) * strideY + ( bu + 1 );
				const b3VoxelBrick* cur = bricks + dir[dIdx];
				const b3VoxelBrick* nbr = sameBrick ? cur : ( bricks + dir[dIdx + wSign * strideZ] );
				int ox = bu << 3;
				int lu0 = b3MaxInt( 0, uTile - ox );
				int lu1 = b3MinInt( 7, uEnd - ox );
				int rx = data->cellCountX - ox;
				if ( rx <= 0 ) continue;
				if ( lu1 >= rx ) lu1 = rx - 1;
				if ( lu0 > lu1 ) continue;
				uint8_t uWinMask = (uint8_t)( ( ( 1u << ( lu1 - lu0 + 1 ) ) - 1u ) << lu0 );
				int destShift = ox - uTile;
				uint64_t fSlice = cur->words[lw] & ~nbr->words[nlw];
				if ( fSlice == 0ULL ) continue;

				for ( int lv = lv0; lv <= lv1; ++lv )
				{
					int gy = oy + lv;
					if ( gy >= data->cellCountY ) break;
					uint8_t fRow = (uint8_t)( ( fSlice >> ( lv << 3 ) ) & 0xFFULL ) & uWinMask;
					if ( fRow != 0u )
					{
						uint32_t shifted = destShift >= 0 ? ( (uint32_t)fRow << destShift ) : ( (uint32_t)fRow >> ( -destShift ) );
						mask[gy - vTile] |= shifted;
						any = true;
					}
				}
			}
		}
		return any;
	}

	// +X / -X: u = Y, v = Z.
	B3_UNUSED( uAxis, vAxis );
	int nbw = bw + ( ( lw == 7 && wSign > 0 ) ? 1 : ( ( lw == 0 && wSign < 0 ) ? -1 : 0 ) );
	bool sameBrick = ( nbw == bw );
	int nlw = sameBrick ? ( lw + wSign ) : ( wSign > 0 ? 0 : 7 );
	for ( int bv = bv0; bv <= bv1; ++bv )
	{
		int oz = bv << 3;
		int lv0 = b3MaxInt( 0, vTile - oz );
		int lv1 = b3MinInt( 7, vEnd - oz );
		for ( int bu = bu0; bu <= bu1; ++bu )
		{
			int bBit = ( bv * data->brickCountY + bu ) * bCountX + bw;
			if ( !b3VoxelBitTest( surf, bBit ) )
			{
				continue;
			}
			int dIdx = ( bv + 1 ) * strideZ + ( bu + 1 ) * strideY + ( bw + 1 );
			const b3VoxelBrick* cur = bricks + dir[dIdx];
			const b3VoxelBrick* nbr = sameBrick ? cur : ( bricks + dir[dIdx + wSign] );
			int oy = bu << 3;
			int lu0 = b3MaxInt( 0, uTile - oy );
			int lu1 = b3MinInt( 7, uEnd - oy );
			int ry = data->cellCountY - oy;
			if ( ry <= 0 ) continue;
			if ( lu1 >= ry ) lu1 = ry - 1;
			if ( lu0 > lu1 ) continue;
			uint8_t uWinMask = (uint8_t)( ( ( 1u << ( lu1 - lu0 + 1 ) ) - 1u ) << lu0 );
			int destShift = oy - uTile;

			for ( int lv = lv0; lv <= lv1; ++lv )
			{
				int gz = oz + lv;
				if ( gz >= data->cellCountZ ) break;
				uint64_t cCol = ( cur->words[lv] >> lw ) & 0x0101010101010101ULL;
				if ( cCol == 0ULL ) continue;
				uint64_t nCol = ( nbr->words[lv] >> nlw ) & 0x0101010101010101ULL;
				uint64_t fCol = cCol & ~nCol;
				if ( fCol == 0ULL ) continue;
				uint8_t fByte = (uint8_t)( ( fCol * 0x0102040810204080ULL ) >> 56 ) & uWinMask;
				if ( fByte != 0u )
				{
					uint32_t shifted = destShift >= 0 ? ( (uint32_t)fByte << destShift ) : ( (uint32_t)fByte >> ( -destShift ) );
					mask[gz - vTile] |= shifted;
					any = true;
				}
			}
		}
	}
	return any;
}

static inline uint32_t b3VoxelByteNonZeroMask( uint64_t v )
{
	uint64_t nz = ( ( ( v & 0x7F7F7F7F7F7F7F7FULL ) + 0x7F7F7F7F7F7F7F7FULL ) | v ) & 0x8080808080808080ULL;
	return (uint32_t)( ( ( nz >> 7 ) * 0x0102040810204080ULL ) >> 56 );
}

static inline int b3VoxelCLZ64( uint64_t v )
{
	uint32_t hi = (uint32_t)( v >> 32 );
	if ( hi != 0u )
	{
		return (int)b3CLZ32( hi );
	}
	return 32 + (int)b3CLZ32( (uint32_t)v );
}

// Single-pass brick pre-scan computing which slice indices w in [lo..hi] contain at least one
// exposed face for each of the 6 cardinal directions (bit (w - lo[wAxis]) in active[d]).
// Returns false if no surface voxel overlaps [lo..hi] at all.
static inline bool b3VoxelActiveFaceSlices( const b3VoxelData* data, const int lo[3], const int hi[3],
											uint64_t active[6] )
{
	for ( int d = 0; d < 6; ++d )
	{
		active[d] = 0ULL;
	}
	bool wideAxis[3] = {
		( hi[0] - lo[0] ) >= 64,
		( hi[1] - lo[1] ) >= 64,
		( hi[2] - lo[2] ) >= 64,
	};
	bool anySurf = false;
	const uint64_t* surfBits = data->surfaceBricks;
	const uint16_t* dir = data->directory;
	const b3VoxelBrick* bricks = data->bricks;
	int bCountX = data->brickCountX;
	int bCountY = data->brickCountY;
	int strideY = data->dirStrideY;
	int strideZ = data->dirStrideZ;

	for ( int bz = lo[2] >> 3; bz <= hi[2] >> 3; ++bz )
	{
		int oz = bz << 3;
		int lz0 = b3MaxInt( 0, lo[2] - oz );
		int lz1 = b3MinInt( 7, hi[2] - oz );
		for ( int by = lo[1] >> 3; by <= hi[1] >> 3; ++by )
		{
			int oy = by << 3;
			int ly0 = b3MaxInt( 0, lo[1] - oy );
			int ly1 = b3MinInt( 7, hi[1] - oy );
			for ( int bx = lo[0] >> 3; bx <= hi[0] >> 3; ++bx )
			{
				int bBit = ( bz * bCountY + by ) * bCountX + bx;
				if ( !b3VoxelBitTest( surfBits, bBit ) )
				{
					continue;
				}
				int ox = bx << 3;
				int lx0 = b3MaxInt( 0, lo[0] - ox );
				int lx1 = b3MinInt( 7, hi[0] - ox );
				int dIdx = ( bz + 1 ) * strideZ + ( by + 1 ) * strideY + ( bx + 1 );
				const b3VoxelBrick* cur = bricks + dir[dIdx];
				const b3VoxelBrick* px = bricks + dir[dIdx + 1];
				const b3VoxelBrick* nx = bricks + dir[dIdx - 1];
				const b3VoxelBrick* py = bricks + dir[dIdx + strideY];
				const b3VoxelBrick* ny = bricks + dir[dIdx - strideY];
				const b3VoxelBrick* pz = bricks + dir[dIdx + strideZ];
				const b3VoxelBrick* nz = bricks + dir[dIdx - strideZ];
				bool fullInterior = ( ox + 8 <= data->cellCountX ) && ( oy + 8 <= data->cellCountY ) &&
									( oz + 8 <= data->cellCountZ );

				uint64_t xMask = ( ( 1ULL << ( lx1 - lx0 + 1 ) ) - 1ULL ) << lx0;
				uint64_t winMask = 0ULL;
				for ( int ly = ly0; ly <= ly1; ++ly )
				{
					winMask |= xMask << ( ly << 3 );
				}

				uint64_t foldX0 = 0ULL, foldX1 = 0ULL;
				uint64_t foldY0 = 0ULL, foldY1 = 0ULL;
				for ( int lz = lz0; lz <= lz1; ++lz )
				{
					uint64_t im = fullInterior ? winMask : ( winMask & b3VoxelInteriorSliceMask( data, bx, by, bz, lz ) );
					if ( im == 0ULL ) continue;
					uint64_t faces[6];
					b3VoxelSliceExposedMasks( cur, px, nx, py, ny, pz, nz, lz, im, faces );
					uint64_t any = faces[0] | faces[1] | faces[2] | faces[3] | faces[4] | faces[5];
					if ( any == 0ULL ) continue;
					anySurf = true;

					foldX0 |= faces[0];
					foldX1 |= faces[1];
					foldY0 |= faces[2];
					foldY1 |= faces[3];
					if ( faces[4] != 0ULL )
					{
						active[4] |= wideAxis[2] ? ~0ULL : ( 1ULL << ( oz + lz - lo[2] ) );
					}
					if ( faces[5] != 0ULL )
					{
						active[5] |= wideAxis[2] ? ~0ULL : ( 1ULL << ( oz + lz - lo[2] ) );
					}
				}

				if ( foldX0 != 0ULL )
				{
					if ( wideAxis[0] ) active[0] = ~0ULL;
					else
					{
						foldX0 |= foldX0 >> 32;
						foldX0 |= foldX0 >> 16;
						foldX0 |= foldX0 >> 8;
						uint64_t xb = foldX0 & 0xFFULL;
						active[0] |= ( ox >= lo[0] ) ? ( xb << ( ox - lo[0] ) ) : ( xb >> ( lo[0] - ox ) );
					}
				}
				if ( foldX1 != 0ULL )
				{
					if ( wideAxis[0] ) active[1] = ~0ULL;
					else
					{
						foldX1 |= foldX1 >> 32;
						foldX1 |= foldX1 >> 16;
						foldX1 |= foldX1 >> 8;
						uint64_t xb = foldX1 & 0xFFULL;
						active[1] |= ( ox >= lo[0] ) ? ( xb << ( ox - lo[0] ) ) : ( xb >> ( lo[0] - ox ) );
					}
				}
				if ( foldY0 != 0ULL )
				{
					if ( wideAxis[1] ) active[2] = ~0ULL;
					else
					{
						uint64_t yb = (uint64_t)b3VoxelByteNonZeroMask( foldY0 );
						active[2] |= ( oy >= lo[1] ) ? ( yb << ( oy - lo[1] ) ) : ( yb >> ( lo[1] - oy ) );
					}
				}
				if ( foldY1 != 0ULL )
				{
					if ( wideAxis[1] ) active[3] = ~0ULL;
					else
					{
						uint64_t yb = (uint64_t)b3VoxelByteNonZeroMask( foldY1 );
						active[3] |= ( oy >= lo[1] ) ? ( yb << ( oy - lo[1] ) ) : ( yb >> ( lo[1] - oy ) );
					}
				}
			}
		}
	}
	return anySurf;
}

// Reference-counting helpers used by shape.c and world_snapshot.c.
void b3RetainVoxelData( b3VoxelData* data, bool asShape );
void b3ReleaseVoxelData( b3VoxelData* data, bool asShape );

// Closest point helpers shared by voxel.c and voxel_contact.c.
b3Vec3 b3VoxelClosestPointOnAABB( b3AABB box, b3Vec3 p );
float b3VoxelSegmentToAABB( b3Vec3 p1, b3Vec3 p2, b3AABB box, b3Vec3* outSeg, b3Vec3* outBox );
bool b3VoxelVoronoiActive( const b3VoxelData* data, int ix, int iy, int iz, uint8_t fmask, int sx, int sy, int sz );
bool b3VoxelFindEscape( const b3VoxelData* data, b3Vec3 localPoint, b3Vec3* outNormal, float* outDist, int* outX, int* outY,
						int* outZ );

// Overlap helper returning exact hit cell and local witness point (voxel_query.c).
bool b3OverlapVoxelAt( const b3VoxelData* data, b3Transform shapeTransform, const b3ShapeProxy* proxy,
					   int outCell[3], b3Vec3* outPoint );

// Mover, TOI & nonlinear cast entry points (voxel_mover.c).
int b3CollideMoverAndVoxelAbove( b3PlaneResult* planes, int capacity, const b3VoxelData* data, const b3Capsule* mover,
								 float minY );
b3TOIOutput b3VoxelTimeOfImpact( const b3VoxelData* data, const b3Shape* shapeB, const b3Sweep* sweepA, const b3Sweep* sweepB,
								 float maxFraction );

// Narrowphase entry points (voxel_pair.c).
int b3CollideVoxelInternal( b3Manifold* outManifolds, int maxManifolds, const b3VoxelData* data, const b3Shape* shapeB,
							b3Transform xfBtoA, bool enableSpeculative, b3Arena* arena );
int b3CollideVoxelAndShapeSpec( b3Manifold* manifolds, int capacity, const b3VoxelData* data, const b3Shape* shapeB,
								b3Transform transformBtoA, float specDist );
bool b3ComputeVoxelManifolds( b3World* world, b3Contact* contact, const b3Shape* shapeA, const b3WorldTransform* transformA,
							  const b3Shape* shapeB, const b3WorldTransform* transformB, b3Vec3 localCenterB,
							  bool enableSpeculative, bool flip, const b3Transform* cachedXfBtoA,
							  const b3Arena* parentArena );

bool b3ComputeVoxelPairManifolds( b3World* world, b3Contact* contact, const b3Shape* shapeA, const b3WorldTransform* transformA,
								  const b3Shape* shapeB, const b3WorldTransform* transformB, b3Vec3 localCenterB,
								  bool enableSpeculative, const b3Transform* cachedXfBtoA, const b3Arena* parentArena );

// Standalone collision helper (used by tests & benchmarks).
int b3CollideVoxelAndShape( b3Manifold* manifolds, int capacity, const b3VoxelData* data, const b3Shape* shapeB,
							b3Transform transformBtoA, bool enableSpeculative );
