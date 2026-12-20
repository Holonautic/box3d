// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "voxel.h"

#include "aabb.h"
#include "ctz.h"
#include "math_internal.h"
#include "shape.h"

#include "box3d/constants.h"
#include "box3d/math_functions.h"

#include <float.h>
#include <math.h>
#include <string.h>

// 256-entry row LUTs for exact analytical brick mass & 3x3 inertia (1.5 KiB total in .rodata).
// Entry b represents 8 voxels along X: bit lx corresponds to half-cell coordinate u = 2*lx + 1.
static const uint16_t b3_voxPop8[256] = {
	0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 5,
	1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 5, 2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6,
	1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 5, 2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6,
	2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6, 3, 4, 4, 5, 4, 5, 5, 6, 4, 5, 5, 6, 5, 6, 6, 7,
	1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 5, 2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6,
	2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6, 3, 4, 4, 5, 4, 5, 5, 6, 4, 5, 5, 6, 5, 6, 6, 7,
	2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6, 3, 4, 4, 5, 4, 5, 5, 6, 4, 5, 5, 6, 5, 6, 6, 7,
	3, 4, 4, 5, 4, 5, 5, 6, 4, 5, 5, 6, 5, 6, 6, 7, 4, 5, 5, 6, 5, 6, 6, 7, 5, 6, 6, 7, 6, 7, 7, 8,
};

// sum_{lx in row} (2*lx + 1)
static const uint16_t b3_voxSumX8[256] = {
	0,	1,	3,	4,	5,	6,	8,	9,	7,	8,	10, 11, 12, 13, 15, 16, 9,	10, 12, 13, 14, 15, 17, 18, 16, 17, 19, 20, 21, 22, 24, 25,
	11, 12, 14, 15, 16, 17, 19, 20, 18, 19, 21, 22, 23, 24, 26, 27, 20, 21, 23, 24, 25, 26, 28, 29, 27, 28, 30, 31, 32, 33, 35, 36,
	13, 14, 16, 17, 18, 19, 21, 22, 20, 21, 23, 24, 25, 26, 28, 29, 22, 23, 25, 26, 27, 28, 30, 31, 29, 30, 32, 33, 34, 35, 37, 38,
	24, 25, 27, 28, 29, 30, 32, 33, 31, 32, 34, 35, 36, 37, 39, 40, 33, 34, 36, 37, 38, 39, 41, 42, 40, 41, 43, 44, 45, 46, 48, 49,
	15, 16, 18, 19, 20, 21, 23, 24, 22, 23, 25, 26, 27, 28, 30, 31, 24, 25, 27, 28, 29, 30, 32, 33, 31, 32, 34, 35, 36, 37, 39, 40,
	26, 27, 29, 30, 31, 32, 34, 35, 33, 34, 36, 37, 38, 39, 41, 42, 35, 36, 38, 39, 40, 41, 43, 44, 42, 43, 45, 46, 47, 48, 50, 51,
	28, 29, 31, 32, 33, 34, 36, 37, 35, 36, 38, 39, 40, 41, 43, 44, 37, 38, 40, 41, 42, 43, 45, 46, 44, 45, 47, 48, 49, 50, 52, 53,
	39, 40, 42, 43, 44, 45, 47, 48, 46, 47, 49, 50, 51, 52, 54, 55, 48, 49, 51, 52, 53, 54, 56, 57, 55, 56, 58, 59, 60, 61, 63, 64,
};

// sum_{lx in row} (2*lx + 1)^2
static const uint16_t b3_voxSumX2_8[256] = {
	0,	 1,	  9,   10,	25,	 26,  34,  35,	49,	 50,  58,  59,	74,	 75,  83,  84,
	81,	 82,  90,  91,	106, 107, 115, 116, 130, 131, 139, 140, 155, 156, 164, 165,
	121, 122, 130, 131, 146, 147, 155, 156, 170, 171, 179, 180, 195, 196, 204, 205,
	202, 203, 211, 212, 227, 228, 236, 237, 251, 252, 260, 261, 276, 277, 285, 286,
	169, 170, 178, 179, 194, 195, 203, 204, 218, 219, 227, 228, 243, 244, 252, 253,
	250, 251, 259, 260, 275, 276, 284, 285, 299, 300, 308, 309, 324, 325, 333, 334,
	290, 291, 299, 300, 315, 316, 324, 325, 339, 340, 348, 349, 364, 365, 373, 374,
	371, 372, 380, 381, 396, 397, 405, 406, 420, 421, 429, 430, 445, 446, 454, 455,
	225, 226, 234, 235, 250, 251, 259, 260, 274, 275, 283, 284, 299, 300, 308, 309,
	306, 307, 315, 316, 331, 332, 340, 341, 355, 356, 364, 365, 380, 381, 389, 390,
	346, 347, 355, 356, 371, 372, 380, 381, 395, 396, 404, 405, 420, 421, 429, 430,
	427, 428, 436, 437, 452, 453, 461, 462, 476, 477, 485, 486, 501, 502, 510, 511,
	394, 395, 403, 404, 419, 420, 428, 429, 443, 444, 452, 453, 468, 469, 477, 478,
	475, 476, 484, 485, 500, 501, 509, 510, 524, 525, 533, 534, 549, 550, 558, 559,
	515, 516, 524, 525, 540, 541, 549, 550, 564, 565, 573, 574, 589, 590, 598, 599,
	596, 597, 605, 606, 621, 622, 630, 631, 645, 646, 654, 655, 670, 671, 679, 680,
};

static inline int b3VoxAtomicAdd( int* value, int delta )
{
	return b3AtomicFetchAddIntRaw( value, delta );
}

static inline int b3VoxDirCount( const b3VoxelData* data )
{
	return data->dirStrideZ * ( data->brickCountZ + 2 );
}

static inline b3VoxelBrick* b3VoxAllocBricksAligned( int capacity, int* outAlignPad )
{
	size_t rawBytes = (size_t)capacity * sizeof( b3VoxelBrick ) + 63u;
	uint8_t* raw = (uint8_t*)b3Alloc( rawBytes );
	uintptr_t addr = (uintptr_t)raw;
	uintptr_t aligned = ( addr + 63u ) & ~(uintptr_t)63u;
	*outAlignPad = (int)( aligned - addr );
	return (b3VoxelBrick*)aligned;
}

static inline void b3VoxFreeBricksAligned( b3VoxelBrick* bricks, int capacity, int alignPad )
{
	if ( bricks == NULL )
	{
		return;
	}
	uint8_t* raw = (uint8_t*)bricks - alignPad;
	b3Free( raw, (size_t)capacity * sizeof( b3VoxelBrick ) + 63u );
}

static inline bool b3VoxIsBrickEmpty( const b3VoxelBrick* b )
{
	uint64_t o = b->words[0] | b->words[1] | b->words[2] | b->words[3] |
				 b->words[4] | b->words[5] | b->words[6] | b->words[7];
	return o == 0ULL;
}

static inline bool b3VoxIsBrickFull( const b3VoxelBrick* b )
{
	uint64_t a = b->words[0] & b->words[1] & b->words[2] & b->words[3] &
				 b->words[4] & b->words[5] & b->words[6] & b->words[7];
	return a == ~0ULL;
}

static inline void b3VoxHaloValidRange( int cellCount, int bCount, int b, int* v0, int* v1 )
{
	if ( b < 0 )
	{
		*v0 = 7;
		*v1 = 8;
	}
	else if ( b >= bCount )
	{
		*v0 = 0;
		*v1 = 1;
	}
	else
	{
		*v0 = 0;
		*v1 = b3MinInt( 8, cellCount + 1 - b * 8 );
	}
}

static inline bool b3VoxHaloMatches( const b3VoxelData* data, int bx, int by, int bz, const b3VoxelBrick* b,
									 bool expectFull )
{
	int vx0, vx1, vy0, vy1, vz0, vz1;
	b3VoxHaloValidRange( data->cellCountX, data->brickCountX, bx, &vx0, &vx1 );
	b3VoxHaloValidRange( data->cellCountY, data->brickCountY, by, &vy0, &vy1 );
	b3VoxHaloValidRange( data->cellCountZ, data->brickCountZ, bz, &vz0, &vz1 );
	uint64_t xMask = ( vx1 - vx0 == 8 ) ? 0xFFULL : ( ( ( 1ULL << ( vx1 - vx0 ) ) - 1ULL ) << vx0 );
	uint64_t sliceMask = 0ULL;
	for ( int ly = vy0; ly < vy1; ++ly )
	{
		sliceMask |= xMask << ( ly << 3 );
	}
	uint64_t want = expectFull ? sliceMask : 0ULL;
	for ( int lz = vz0; lz < vz1; ++lz )
	{
		if ( ( b->words[lz] & sliceMask ) != want )
		{
			return false;
		}
	}
	return true;
}

static inline void b3VoxFreePoolBrick( b3VoxelData* data, uint16_t idx )
{
	B3_ASSERT( idx >= 2u && (int)idx < data->brickPoolCount );
	data->bricks[idx].words[0] = (uint64_t)(uint32_t)data->freeBrickHead;
	data->freeBrickHead = (int)idx;
}

static uint16_t b3VoxAllocPoolBrick( b3VoxelData* data, uint64_t fillWord )
{
	int idx;
	if ( data->freeBrickHead != 0 )
	{
		idx = data->freeBrickHead;
		data->freeBrickHead = (int)(uint32_t)data->bricks[idx].words[0];
	}
	else
	{
		if ( data->brickPoolCount == data->brickPoolCapacity )
		{
			if ( data->brickPoolCapacity >= (int)UINT16_MAX )
			{
				b3Log( "b3VoxelData brick pool exceeded UINT16_MAX\n" );
				return B3_VOXEL_BRICK_EMPTY;
			}
			int newCap = data->brickPoolCapacity * 2;
			if ( newCap > (int)UINT16_MAX )
			{
				newCap = (int)UINT16_MAX;
			}
			int newPad = 0;
			b3VoxelBrick* newBricks = b3VoxAllocBricksAligned( newCap, &newPad );
			memcpy( newBricks, data->bricks, (size_t)data->brickPoolCount * sizeof( b3VoxelBrick ) );
			b3VoxFreeBricksAligned( data->bricks, data->brickPoolCapacity, data->bricksAlignPad );
			data->bricks = newBricks;
			data->brickPoolCapacity = newCap;
			data->bricksAlignPad = newPad;
		}
		idx = data->brickPoolCount++;
	}

	b3VoxelBrick* b = data->bricks + idx;
	for ( int i = 0; i < 8; ++i )
	{
		b->words[i] = fillWord;
	}
	return (uint16_t)idx;
}

static void b3VoxUpdateBrickFlags( b3VoxelData* data, int bx, int by, int bz )
{
	if ( (unsigned)bx >= (unsigned)data->brickCountX || (unsigned)by >= (unsigned)data->brickCountY ||
		 (unsigned)bz >= (unsigned)data->brickCountZ )
	{
		return;
	}

	int bitIdx = b3VoxelBrickBitIndex( data, bx, by, bz );
	int dIdx = b3VoxelDirIndex( data, bx, by, bz );
	uint16_t bIdx = data->directory[dIdx];
	bool wasSurf = b3VoxelBitTest( data->surfaceBricks, bitIdx );
	bool isSurf = false;

	if ( bIdx == B3_VOXEL_BRICK_EMPTY )
	{
		b3VoxelBitClear( data->solidBricks, bitIdx );
		if ( wasSurf )
		{
			b3VoxelBitClear( data->surfaceBricks, bitIdx );
			data->surfaceBrickCount -= 1;
		}
		return;
	}

	bool fullInterior = ( bx * 8 + 8 <= data->cellCountX ) && ( by * 8 + 8 <= data->cellCountY ) &&
						( bz * 8 + 8 <= data->cellCountZ );

	const b3VoxelBrick* cur = data->bricks + bIdx;
	uint16_t i_px = data->directory[dIdx + 1];
	uint16_t i_nx = data->directory[dIdx - 1];
	uint16_t i_py = data->directory[dIdx + data->dirStrideY];
	uint16_t i_ny = data->directory[dIdx - data->dirStrideY];
	uint16_t i_pz = data->directory[dIdx + data->dirStrideZ];
	uint16_t i_nz = data->directory[dIdx - data->dirStrideZ];

	if ( bIdx == B3_VOXEL_BRICK_FULL && fullInterior )
	{
		b3VoxelBitSet( data->solidBricks, bitIdx );
		isSurf = !( i_px == B3_VOXEL_BRICK_FULL && i_nx == B3_VOXEL_BRICK_FULL &&
					i_py == B3_VOXEL_BRICK_FULL && i_ny == B3_VOXEL_BRICK_FULL &&
					i_pz == B3_VOXEL_BRICK_FULL && i_nz == B3_VOXEL_BRICK_FULL );
		if ( isSurf != wasSurf )
		{
			if ( isSurf )
			{
				b3VoxelBitSet( data->surfaceBricks, bitIdx );
				data->surfaceBrickCount += 1;
			}
			else
			{
				b3VoxelBitClear( data->surfaceBricks, bitIdx );
				data->surfaceBrickCount -= 1;
			}
		}
		return;
	}

	const b3VoxelBrick* px = data->bricks + i_px;
	const b3VoxelBrick* nx = data->bricks + i_nx;
	const b3VoxelBrick* py = data->bricks + i_py;
	const b3VoxelBrick* ny = data->bricks + i_ny;
	const b3VoxelBrick* pz = data->bricks + i_pz;
	const b3VoxelBrick* nz = data->bricks + i_nz;

	uint64_t anySolid = 0ULL;
	uint64_t anySurf = 0ULL;
	for ( int lz = 0; lz < 8; ++lz )
	{
		uint64_t im = fullInterior ? ~0ULL : b3VoxelInteriorSliceMask( data, bx, by, bz, lz );
		uint64_t c = cur->words[lz] & im;
		anySolid |= c;
		if ( c != 0ULL && anySurf == 0ULL )
		{
			anySurf |= b3VoxelSliceAnyExposed( cur, px, nx, py, ny, pz, nz, lz, im );
		}
	}

	if ( anySolid != 0ULL )
	{
		b3VoxelBitSet( data->solidBricks, bitIdx );
	}
	else
	{
		b3VoxelBitClear( data->solidBricks, bitIdx );
	}

	isSurf = ( anySurf != 0ULL );
	if ( isSurf != wasSurf )
	{
		if ( isSurf )
		{
			b3VoxelBitSet( data->surfaceBricks, bitIdx );
			data->surfaceBrickCount += 1;
		}
		else
		{
			b3VoxelBitClear( data->surfaceBricks, bitIdx );
			data->surfaceBrickCount -= 1;
		}
	}
}

static inline int b3VoxCLZ64( uint64_t v )
{
	uint32_t hi = (uint32_t)( v >> 32 );
	if ( hi != 0u )
	{
		return (int)b3CLZ32( hi );
	}
	return 32 + (int)b3CLZ32( (uint32_t)v );
}

static void b3VoxAccumAABBBrick( const b3VoxelData* data, int bLinear, bool useSurface, int* minX, int* minY, int* minZ,
								 int* maxX, int* maxY, int* maxZ )
{
	int bxy = data->brickCountX * data->brickCountY;
	int bz = bLinear / bxy;
	int rem = bLinear - bz * bxy;
	int by = rem / data->brickCountX;
	int bx = rem - by * data->brickCountX;

	int ox = bx << 3;
	int oy = by << 3;
	int oz = bz << 3;
	int ux = b3MinInt( ox + 7, data->cellCountX - 1 );
	int uy = b3MinInt( oy + 7, data->cellCountY - 1 );
	int uz = b3MinInt( oz + 7, data->cellCountZ - 1 );

	// Skip detailed scan if brick cannot possibly expand any face of the current AABB.
	if ( ox >= *minX && ux <= *maxX && oy >= *minY && uy <= *maxY && oz >= *minZ && uz <= *maxZ )
	{
		return;
	}

	int strideY = data->dirStrideY;
	int strideZ = data->dirStrideZ;
	int dIdx = b3VoxelDirIndex( data, bx, by, bz );
	uint16_t bIdx = data->directory[dIdx];
	if ( !useSurface && bIdx == B3_VOXEL_BRICK_FULL )
	{
		*minX = b3MinInt( *minX, ox );
		*minY = b3MinInt( *minY, oy );
		*minZ = b3MinInt( *minZ, oz );
		*maxX = b3MaxInt( *maxX, ux );
		*maxY = b3MaxInt( *maxY, uy );
		*maxZ = b3MaxInt( *maxZ, uz );
		return;
	}

	bool fullInterior = ( ox + 8 <= data->cellCountX ) && ( oy + 8 <= data->cellCountY ) &&
						( oz + 8 <= data->cellCountZ );
	uint16_t i_px = useSurface ? data->directory[dIdx + 1] : 0u;
	uint16_t i_nx = useSurface ? data->directory[dIdx - 1] : 0u;
	uint16_t i_py = useSurface ? data->directory[dIdx + strideY] : 0u;
	uint16_t i_ny = useSurface ? data->directory[dIdx - strideY] : 0u;
	uint16_t i_pz = useSurface ? data->directory[dIdx + strideZ] : 0u;
	uint16_t i_nz = useSurface ? data->directory[dIdx - strideZ] : 0u;

	if ( useSurface && bIdx == B3_VOXEL_BRICK_FULL && fullInterior )
	{
		// Expand any face bordering an EMPTY brick in O(1); skip the 8-slice scan
		// whenever no face neighbor is a mixed brick.
		if ( i_px == B3_VOXEL_BRICK_EMPTY )
		{
			*minX = b3MinInt( *minX, ux ); *maxX = b3MaxInt( *maxX, ux );
			*minY = b3MinInt( *minY, oy ); *maxY = b3MaxInt( *maxY, uy );
			*minZ = b3MinInt( *minZ, oz ); *maxZ = b3MaxInt( *maxZ, uz );
		}
		if ( i_nx == B3_VOXEL_BRICK_EMPTY )
		{
			*minX = b3MinInt( *minX, ox ); *maxX = b3MaxInt( *maxX, ox );
			*minY = b3MinInt( *minY, oy ); *maxY = b3MaxInt( *maxY, uy );
			*minZ = b3MinInt( *minZ, oz ); *maxZ = b3MaxInt( *maxZ, uz );
		}
		if ( i_py == B3_VOXEL_BRICK_EMPTY )
		{
			*minX = b3MinInt( *minX, ox ); *maxX = b3MaxInt( *maxX, ux );
			*minY = b3MinInt( *minY, uy ); *maxY = b3MaxInt( *maxY, uy );
			*minZ = b3MinInt( *minZ, oz ); *maxZ = b3MaxInt( *maxZ, uz );
		}
		if ( i_ny == B3_VOXEL_BRICK_EMPTY )
		{
			*minX = b3MinInt( *minX, ox ); *maxX = b3MaxInt( *maxX, ux );
			*minY = b3MinInt( *minY, oy ); *maxY = b3MaxInt( *maxY, oy );
			*minZ = b3MinInt( *minZ, oz ); *maxZ = b3MaxInt( *maxZ, uz );
		}
		if ( i_pz == B3_VOXEL_BRICK_EMPTY )
		{
			*minX = b3MinInt( *minX, ox ); *maxX = b3MaxInt( *maxX, ux );
			*minY = b3MinInt( *minY, oy ); *maxY = b3MaxInt( *maxY, uy );
			*minZ = b3MinInt( *minZ, uz ); *maxZ = b3MaxInt( *maxZ, uz );
		}
		if ( i_nz == B3_VOXEL_BRICK_EMPTY )
		{
			*minX = b3MinInt( *minX, ox ); *maxX = b3MaxInt( *maxX, ux );
			*minY = b3MinInt( *minY, oy ); *maxY = b3MaxInt( *maxY, uy );
			*minZ = b3MinInt( *minZ, oz ); *maxZ = b3MaxInt( *maxZ, oz );
		}
		if ( i_px < 2u && i_nx < 2u && i_py < 2u && i_ny < 2u && i_pz < 2u && i_nz < 2u )
		{
			return;
		}
		if ( ox >= *minX && ux <= *maxX && oy >= *minY && uy <= *maxY && oz >= *minZ && uz <= *maxZ )
		{
			return;
		}
	}

	const b3VoxelBrick* b = data->bricks + bIdx;
	const b3VoxelBrick* px = useSurface ? ( data->bricks + i_px ) : NULL;
	const b3VoxelBrick* nx = useSurface ? ( data->bricks + i_nx ) : NULL;
	const b3VoxelBrick* py = useSurface ? ( data->bricks + i_py ) : NULL;
	const b3VoxelBrick* ny = useSurface ? ( data->bricks + i_ny ) : NULL;
	const b3VoxelBrick* pz = useSurface ? ( data->bricks + i_pz ) : NULL;
	const b3VoxelBrick* nz = useSurface ? ( data->bricks + i_nz ) : NULL;

	for ( int lz = 0; lz < 8; ++lz )
	{
		int z = oz + lz;
		if ( z >= data->cellCountZ )
		{
			break;
		}
		uint64_t im = fullInterior ? ~0ULL : b3VoxelInteriorSliceMask( data, bx, by, bz, lz );
		uint64_t slice = useSurface ? b3VoxelSliceAnyExposed( b, px, nx, py, ny, pz, nz, lz, im )
									: ( b->words[lz] & im );
		if ( slice == 0ULL )
		{
			continue;
		}
		*minZ = b3MinInt( *minZ, z );
		*maxZ = b3MaxInt( *maxZ, z );

		int firstBit = (int)b3CTZ64( slice );
		int lastBit = 63 - b3VoxCLZ64( slice );
		*minY = b3MinInt( *minY, oy + ( firstBit >> 3 ) );
		*maxY = b3MaxInt( *maxY, oy + ( lastBit >> 3 ) );

		uint64_t xFold = slice;
		xFold |= xFold >> 32;
		xFold |= xFold >> 16;
		xFold |= xFold >> 8;
		uint32_t xByte = (uint32_t)( xFold & 0xFFULL );
		*minX = b3MinInt( *minX, ox + (int)b3CTZ32( xByte ) );
		*maxX = b3MaxInt( *maxX, ox + ( 31 - (int)b3CLZ32( xByte ) ) );
	}
}

static void b3VoxRecomputeTightAABB( b3VoxelData* data )
{
	if ( data->solidCellCount == 0 )
	{
		data->tightLocalAABB.lowerBound = data->origin;
		data->tightLocalAABB.upperBound = data->origin;
		return;
	}

	bool useSurface = data->surfaceBrickCount > 0;
	const uint64_t* maskWords = useSurface ? data->surfaceBricks : data->solidBricks;
	int w0 = 0;
	while ( w0 < data->maskWordCount && maskWords[w0] == 0ULL )
	{
		++w0;
	}
	if ( w0 >= data->maskWordCount )
	{
		data->tightLocalAABB.lowerBound = data->origin;
		data->tightLocalAABB.upperBound = data->origin;
		return;
	}
	int w1 = data->maskWordCount - 1;
	while ( w1 > w0 && maskWords[w1] == 0ULL )
	{
		--w1;
	}

	int minX = data->cellCountX;
	int minY = data->cellCountY;
	int minZ = data->cellCountZ;
	int maxX = -1;
	int maxY = -1;
	int maxZ = -1;

	// Seed from the first and last set bricks so interior bricks early-skip immediately.
	int firstLinear = ( w0 << 6 ) + (int)b3CTZ64( maskWords[w0] );
	int lastLinear = ( w1 << 6 ) + ( 63 - b3VoxCLZ64( maskWords[w1] ) );
	b3VoxAccumAABBBrick( data, firstLinear, useSurface, &minX, &minY, &minZ, &maxX, &maxY, &maxZ );
	if ( lastLinear != firstLinear )
	{
		b3VoxAccumAABBBrick( data, lastLinear, useSurface, &minX, &minY, &minZ, &maxX, &maxY, &maxZ );
	}

	for ( int w = w0; w <= w1; ++w )
	{
		uint64_t bits = maskWords[w];
		while ( bits != 0ULL )
		{
			int bit = (int)b3CTZ64( bits );
			bits &= bits - 1ULL;
			int bLinear = ( w << 6 ) + bit;
			b3VoxAccumAABBBrick( data, bLinear, useSurface, &minX, &minY, &minZ, &maxX, &maxY, &maxZ );
		}
	}

	if ( maxX < minX )
	{
		data->tightLocalAABB.lowerBound = data->origin;
		data->tightLocalAABB.upperBound = data->origin;
		return;
	}

	float h = data->cellSize;
	data->tightLocalAABB.lowerBound = (b3Vec3){
		data->origin.x + (float)minX * h,
		data->origin.y + (float)minY * h,
		data->origin.z + (float)minZ * h,
	};
	data->tightLocalAABB.upperBound = (b3Vec3){
		data->origin.x + (float)( maxX + 1 ) * h,
		data->origin.y + (float)( maxY + 1 ) * h,
		data->origin.z + (float)( maxZ + 1 ) * h,
	};
}

void b3RetainVoxelData( b3VoxelData* data, bool asShape )
{
	if ( data == NULL )
	{
		return;
	}
	b3VoxAtomicAdd( &data->refCount, 1 );
	if ( asShape )
	{
		b3VoxAtomicAdd( &data->shapeCount, 1 );
	}
}

void b3ReleaseVoxelData( b3VoxelData* data, bool asShape )
{
	if ( data == NULL )
	{
		return;
	}
	if ( asShape )
	{
		int prevShapes = b3VoxAtomicAdd( &data->shapeCount, -1 );
		B3_ASSERT( prevShapes > 0 );
		B3_UNUSED( prevShapes );
	}
	int prevRefs = b3VoxAtomicAdd( &data->refCount, -1 );
	B3_ASSERT( prevRefs > 0 );
	if ( prevRefs == 1 )
	{
		int dirCount = b3VoxDirCount( data );
		b3Free( data->directory, (size_t)dirCount * sizeof( uint16_t ) );
		b3Free( data->solidBricks, (size_t)data->maskWordCount * sizeof( uint64_t ) );
		b3Free( data->surfaceBricks, (size_t)data->maskWordCount * sizeof( uint64_t ) );
		b3VoxFreeBricksAligned( data->bricks, data->brickPoolCapacity, data->bricksAlignPad );
		if ( data->brickMaterials != NULL )
		{
			b3Free( data->brickMaterials, (size_t)dirCount * sizeof( uint8_t ) );
		}
		data->version = 0;
		b3Free( data, sizeof( b3VoxelData ) );
	}
}

b3VoxelDef b3DefaultVoxelDef( void )
{
	b3VoxelDef def = { 0 };
	def.cellSize = 0.1f;
	def.cellCountX = 8;
	def.cellCountY = 8;
	def.cellCountZ = 8;
	def.initialBrickCapacity = 0;
	def.internalValue = B3_SECRET_COOKIE;
	return def;
}

b3VoxelData* b3CreateVoxelData( const b3VoxelDef* def )
{
	B3_CHECK_INPUT_RETURN( def != NULL, NULL );
	B3_CHECK_DEF( def );
	B3_CHECK_INPUT_RETURN( b3IsValidVec3( def->origin ), NULL );
	B3_CHECK_INPUT_RETURN( b3IsValidFloat( def->cellSize ) && def->cellSize > 0.0f, NULL );
	B3_CHECK_INPUT_RETURN( def->cellCountX >= 1 && def->cellCountX <= B3_VOXEL_MAX_DIM, NULL );
	B3_CHECK_INPUT_RETURN( def->cellCountY >= 1 && def->cellCountY <= B3_VOXEL_MAX_DIM, NULL );
	B3_CHECK_INPUT_RETURN( def->cellCountZ >= 1 && def->cellCountZ <= B3_VOXEL_MAX_DIM, NULL );

	int64_t cellProduct = (int64_t)def->cellCountX * (int64_t)def->cellCountY * (int64_t)def->cellCountZ;
	B3_CHECK_INPUT_RETURN( cellProduct <= (int64_t)B3_VOXEL_MAX_CELLS, NULL );

	int brickCountX = ( def->cellCountX + 7 ) >> 3;
	int brickCountY = ( def->cellCountY + 7 ) >> 3;
	int brickCountZ = ( def->cellCountZ + 7 ) >> 3;
	int64_t interiorBricks = (int64_t)brickCountX * (int64_t)brickCountY * (int64_t)brickCountZ;
	int dirStrideY = brickCountX + 2;
	int dirStrideZ = ( brickCountX + 2 ) * ( brickCountY + 2 );
	int64_t dirCount = (int64_t)dirStrideZ * (int64_t)( brickCountZ + 2 );
	B3_CHECK_INPUT_RETURN( interiorBricks <= (int64_t)B3_VOXEL_MAX_CELLS && dirCount <= ( 1 << 24 ), NULL );

	int maskWordCount = ( (int)interiorBricks + 63 ) >> 6;
	int autoCap = b3MinInt( b3MaxInt( 4, (int)interiorBricks + 2 ), 64 );
	int reqCap = def->initialBrickCapacity > 0 ? b3MinInt( def->initialBrickCapacity, (int)UINT16_MAX - 2 ) : 0;
	int poolCap = reqCap > 0 ? b3MaxInt( 2, reqCap + 2 ) : autoCap;
	if ( poolCap > (int)UINT16_MAX )
	{
		poolCap = (int)UINT16_MAX;
	}

	b3VoxelData* data = (b3VoxelData*)b3AllocZero( sizeof( b3VoxelData ) );
	data->version = B3_VOXEL_VERSION;
	data->origin = def->origin;
	data->cellSize = def->cellSize;
	data->invCellSize = 1.0f / def->cellSize;
	data->cellCountX = def->cellCountX;
	data->cellCountY = def->cellCountY;
	data->cellCountZ = def->cellCountZ;
	data->brickCountX = brickCountX;
	data->brickCountY = brickCountY;
	data->brickCountZ = brickCountZ;
	data->dirStrideY = dirStrideY;
	data->dirStrideZ = dirStrideZ;
	data->solidCellCount = 0;
	data->surfaceBrickCount = 0;
	data->tightLocalAABB.lowerBound = def->origin;
	data->tightLocalAABB.upperBound = def->origin;

	data->brickPoolCount = 2;
	data->brickPoolCapacity = poolCap;
	data->freeBrickHead = 0;
	data->maskWordCount = maskWordCount;

	data->directory = (uint16_t*)b3AllocZero( (size_t)dirCount * sizeof( uint16_t ) );
	data->solidBricks = (uint64_t*)b3AllocZero( (size_t)maskWordCount * sizeof( uint64_t ) );
	data->surfaceBricks = (uint64_t*)b3AllocZero( (size_t)maskWordCount * sizeof( uint64_t ) );
	data->bricks = b3VoxAllocBricksAligned( poolCap, &data->bricksAlignPad );
	data->brickMaterials = NULL;

	// Permanent sentinel bricks: 0 = EMPTY, 1 = FULL.
	for ( int i = 0; i < 8; ++i )
	{
		data->bricks[B3_VOXEL_BRICK_EMPTY].words[i] = 0ULL;
		data->bricks[B3_VOXEL_BRICK_FULL].words[i] = ~0ULL;
	}

	data->refCount = 1;
	data->shapeCount = 0;
	return data;
}

void b3DestroyVoxelData( b3VoxelData* data )
{
	b3ReleaseVoxelData( data, false );
}

b3VoxelData* b3CloneVoxelData( const b3VoxelData* source )
{
	if ( source == NULL )
	{
		return NULL;
	}
	B3_CHECK_INPUT_RETURN( source->version == B3_VOXEL_VERSION, NULL );

	b3VoxelData* copy = (b3VoxelData*)b3Alloc( sizeof( b3VoxelData ) );
	*copy = *source;

	int dirCount = b3VoxDirCount( source );
	size_t dirBytes = (size_t)dirCount * sizeof( uint16_t );
	size_t maskBytes = (size_t)source->maskWordCount * sizeof( uint64_t );

	copy->directory = (uint16_t*)b3Alloc( dirBytes );
	memcpy( copy->directory, source->directory, dirBytes );

	copy->solidBricks = (uint64_t*)b3Alloc( maskBytes );
	memcpy( copy->solidBricks, source->solidBricks, maskBytes );

	copy->surfaceBricks = (uint64_t*)b3Alloc( maskBytes );
	memcpy( copy->surfaceBricks, source->surfaceBricks, maskBytes );

	copy->bricks = b3VoxAllocBricksAligned( source->brickPoolCapacity, &copy->bricksAlignPad );
	memcpy( copy->bricks, source->bricks, (size_t)source->brickPoolCount * sizeof( b3VoxelBrick ) );

	if ( source->brickMaterials != NULL )
	{
		copy->brickMaterials = (uint8_t*)b3Alloc( (size_t)dirCount * sizeof( uint8_t ) );
		memcpy( copy->brickMaterials, source->brickMaterials, (size_t)dirCount * sizeof( uint8_t ) );
	}
	else
	{
		copy->brickMaterials = NULL;
	}

	copy->refCount = 1;
	copy->shapeCount = 0;
	return copy;
}

b3VoxelData* b3ShareVoxelData( b3VoxelData* data )
{
	if ( data == NULL )
	{
		return NULL;
	}
	b3RetainVoxelData( data, false );
	return data;
}

bool b3VoxelData_IsShared( const b3VoxelData* data )
{
	if ( data == NULL )
	{
		return false;
	}
	return b3AtomicLoadIntRaw( &data->refCount ) > 1;
}

static inline void b3VoxMarkDirtyBrick( uint64_t* dirtyBits, int brickIdx, int* dirtyList, int* dirtyCount, int dirtyCap )
{
	uint64_t mask = 1ULL << ( brickIdx & 63 );
	if ( ( dirtyBits[brickIdx >> 6] & mask ) == 0ULL )
	{
		dirtyBits[brickIdx >> 6] |= mask;
		if ( *dirtyCount < dirtyCap )
		{
			dirtyList[( *dirtyCount )++] = brickIdx;
		}
	}
}

void b3VoxelData_SetCells( b3VoxelData* data, const b3VoxelEdit* edits, int count )
{
	if ( data == NULL || edits == NULL || count <= 0 )
	{
		return;
	}
	B3_CHECK_INPUT( data->version == B3_VOXEL_VERSION );

	int nx = data->cellCountX;
	int ny = data->cellCountY;
	int nz = data->cellCountZ;
	int bCountX = data->brickCountX;
	int bCountY = data->brickCountY;
	int bCountZ = data->brickCountZ;
	int totalInteriorBricks = bCountX * bCountY * bCountZ;
	int dirCount = b3VoxDirCount( data );

	// Track unique dirty bricks so surfaceBricks refreshes once per touched brick.
	uint64_t stackDirtyWords[32] = { 0 };
	int stackDirtyList[256];
	uint64_t* dirtyBits = stackDirtyWords;
	int* dirtyList = stackDirtyList;
	int dirtyCap = 256;
	int dirtyCount = 0;
	bool heapDirty = false;
	if ( data->maskWordCount > 32 )
	{
		dirtyBits = (uint64_t*)b3AllocZero( (size_t)data->maskWordCount * sizeof( uint64_t ) );
		dirtyCap = b3MinInt( totalInteriorBricks, 16384 );
		dirtyList = (int*)b3Alloc( (size_t)dirtyCap * sizeof( int ) );
		heapDirty = true;
	}

	int prevSurf = data->surfaceBrickCount;
	b3AABB oldAABB = data->tightLocalAABB;
	int editMinX = nx + 1, editMinY = ny + 1, editMinZ = nz + 1;
	int editMaxX = -2, editMaxY = -2, editMaxZ = -2;

	for ( int i = 0; i < count; ++i )
	{
		int x = (int)edits[i].x;
		int y = (int)edits[i].y;
		int z = (int)edits[i].z;
		if ( x < -1 || x > nx || y < -1 || y > ny || z < -1 || z > nz )
		{
			continue;
		}

		bool solid = edits[i].solid != 0u;
		uint8_t material = edits[i].material;
		bool interior = ( x >= 0 && x < nx && y >= 0 && y < ny && z >= 0 && z < nz );

		int bx = b3VoxelFloorDiv8( x );
		int by = b3VoxelFloorDiv8( y );
		int bz = b3VoxelFloorDiv8( z );
		bool isInteriorBrick = (unsigned)bx < (unsigned)bCountX &&
							   (unsigned)by < (unsigned)bCountY &&
							   (unsigned)bz < (unsigned)bCountZ;
		int lx = x - bx * 8;
		int ly = y - by * 8;
		int lz = z - bz * 8;

		int dIdx = b3VoxelDirIndex( data, bx, by, bz );
		uint16_t bIdx = data->directory[dIdx];
		uint64_t bit = 1ULL << ( ( ly << 3 ) | lx );

		if ( interior && solid && material != 0u && data->brickMaterials == NULL )
		{
			data->brickMaterials = (uint8_t*)b3AllocZero( (size_t)dirCount * sizeof( uint8_t ) );
		}
		if ( interior && solid && data->brickMaterials != NULL )
		{
			data->brickMaterials[dIdx] = material;
		}

		bool wasSolid = ( ( data->bricks[bIdx].words[lz] & bit ) != 0ULL );
		if ( wasSolid == solid )
		{
			continue;
		}

		if ( bIdx == B3_VOXEL_BRICK_EMPTY )
		{
			bIdx = b3VoxAllocPoolBrick( data, 0ULL );
			if ( bIdx == B3_VOXEL_BRICK_EMPTY )
			{
				continue;
			}
			data->directory[dIdx] = bIdx;
			data->bricks[bIdx].words[lz] |= bit;
		}
		else if ( bIdx == B3_VOXEL_BRICK_FULL )
		{
			bIdx = b3VoxAllocPoolBrick( data, ~0ULL );
			if ( bIdx == B3_VOXEL_BRICK_EMPTY )
			{
				continue;
			}
			data->directory[dIdx] = bIdx;
			data->bricks[bIdx].words[lz] &= ~bit;
		}
		else
		{
			b3VoxelBrick* b = data->bricks + bIdx;
			if ( solid )
			{
				b->words[lz] |= bit;
				bool allFull = isInteriorBrick ? b3VoxIsBrickFull( b ) : b3VoxHaloMatches( data, bx, by, bz, b, true );
				if ( allFull )
				{
					b3VoxFreePoolBrick( data, bIdx );
					data->directory[dIdx] = B3_VOXEL_BRICK_FULL;
				}
			}
			else
			{
				b->words[lz] &= ~bit;
				bool allEmpty = isInteriorBrick ? b3VoxIsBrickEmpty( b ) : b3VoxHaloMatches( data, bx, by, bz, b, false );
				if ( allEmpty )
				{
					b3VoxFreePoolBrick( data, bIdx );
					data->directory[dIdx] = B3_VOXEL_BRICK_EMPTY;
				}
			}
		}

		if ( interior )
		{
			data->solidCellCount += solid ? 1 : -1;
		}
		editMinX = b3MinInt( editMinX, x );
		editMinY = b3MinInt( editMinY, y );
		editMinZ = b3MinInt( editMinZ, z );
		editMaxX = b3MaxInt( editMaxX, x );
		editMaxY = b3MaxInt( editMaxY, y );
		editMaxZ = b3MaxInt( editMaxZ, z );

		// Mark interior brick and its 6 neighbors for surface refresh.
		const int offsets[7][3] = { { 0, 0, 0 }, { 1, 0, 0 }, { -1, 0, 0 }, { 0, 1, 0 },
									{ 0, -1, 0 }, { 0, 0, 1 }, { 0, 0, -1 } };
		for ( int k = 0; k < 7; ++k )
		{
			int nbx = bx + offsets[k][0];
			int nby = by + offsets[k][1];
			int nbz = bz + offsets[k][2];
			if ( (unsigned)nbx < (unsigned)bCountX && (unsigned)nby < (unsigned)bCountY &&
				 (unsigned)nbz < (unsigned)bCountZ )
			{
				int brickBit = b3VoxelBrickBitIndex( data, nbx, nby, nbz );
				b3VoxMarkDirtyBrick( dirtyBits, brickBit, dirtyList, &dirtyCount, dirtyCap );
			}
		}
	}

	int bxy = bCountX * bCountY;
	if ( dirtyCount < dirtyCap )
	{
		for ( int i = 0; i < dirtyCount; ++i )
		{
			int bLinear = dirtyList[i];
			int bz = bLinear / bxy;
			int rem = bLinear - bz * bxy;
			int by = rem / bCountX;
			int bx = rem - by * bCountX;
			b3VoxUpdateBrickFlags( data, bx, by, bz );
		}
	}
	else
	{
		for ( int bz = 0; bz < bCountZ; ++bz )
		{
			for ( int by = 0; by < bCountY; ++by )
			{
				for ( int bx = 0; bx < bCountX; ++bx )
				{
					if ( b3VoxelBitTest( dirtyBits, b3VoxelBrickBitIndex( data, bx, by, bz ) ) )
					{
						b3VoxUpdateBrickFlags( data, bx, by, bz );
					}
				}
			}
		}
	}

	if ( heapDirty )
	{
		b3Free( dirtyBits, (size_t)data->maskWordCount * sizeof( uint64_t ) );
		b3Free( dirtyList, (size_t)dirtyCap * sizeof( int ) );
	}

	if ( dirtyCount > 0 )
	{
		if ( data->solidCellCount == 0 )
		{
			data->tightLocalAABB.lowerBound = data->origin;
			data->tightLocalAABB.upperBound = data->origin;
		}
		else
		{
			bool skipRecompute = false;
			if ( prevSurf > 0 && data->surfaceBrickCount > 0 && editMaxX >= editMinX )
			{
				float invH = data->invCellSize;
				int oldLoX = (int)floorf( ( oldAABB.lowerBound.x - data->origin.x ) * invH + 0.5f );
				int oldLoY = (int)floorf( ( oldAABB.lowerBound.y - data->origin.y ) * invH + 0.5f );
				int oldLoZ = (int)floorf( ( oldAABB.lowerBound.z - data->origin.z ) * invH + 0.5f );
				int oldHiX = (int)floorf( ( oldAABB.upperBound.x - data->origin.x ) * invH + 0.5f ) - 1;
				int oldHiY = (int)floorf( ( oldAABB.upperBound.y - data->origin.y ) * invH + 0.5f ) - 1;
				int oldHiZ = (int)floorf( ( oldAABB.upperBound.z - data->origin.z ) * invH + 0.5f ) - 1;
				if ( editMinX - 1 > oldLoX && editMaxX + 1 < oldHiX &&
					 editMinY - 1 > oldLoY && editMaxY + 1 < oldHiY &&
					 editMinZ - 1 > oldLoZ && editMaxZ + 1 < oldHiZ )
				{
					skipRecompute = true;
				}
			}
			if ( !skipRecompute )
			{
				b3VoxRecomputeTightAABB( data );
			}
		}
	}
}

static void b3VoxFillBoxRange( b3VoxelData* data, int x0, int y0, int z0, int x1, int y1, int z1, bool solid,
							   bool* anyChanged, int* changedBx0, int* changedBy0, int* changedBz0,
							   int* changedBx1, int* changedBy1, int* changedBz1 )
{
	x0 = b3MaxInt( x0, -1 );
	y0 = b3MaxInt( y0, -1 );
	z0 = b3MaxInt( z0, -1 );
	x1 = b3MinInt( x1, data->cellCountX + 1 );
	y1 = b3MinInt( y1, data->cellCountY + 1 );
	z1 = b3MinInt( z1, data->cellCountZ + 1 );
	if ( x0 >= x1 || y0 >= y1 || z0 >= z1 )
	{
		return;
	}

	int bx0 = b3VoxelFloorDiv8( x0 );
	int by0 = b3VoxelFloorDiv8( y0 );
	int bz0 = b3VoxelFloorDiv8( z0 );
	int bx1 = b3VoxelFloorDiv8( x1 - 1 );
	int by1 = b3VoxelFloorDiv8( y1 - 1 );
	int bz1 = b3VoxelFloorDiv8( z1 - 1 );

	for ( int bz = bz0; bz <= bz1; ++bz )
	{
		int oz = bz * 8;
		int lz0 = b3MaxInt( 0, z0 - oz );
		int lz1 = b3MinInt( 8, z1 - oz );
		bool fullZ = ( lz0 == 0 && lz1 == 8 );

		for ( int by = by0; by <= by1; ++by )
		{
			int oy = by * 8;
			int ly0 = b3MaxInt( 0, y0 - oy );
			int ly1 = b3MinInt( 8, y1 - oy );
			bool fullY = ( ly0 == 0 && ly1 == 8 );

			for ( int bx = bx0; bx <= bx1; ++bx )
			{
				int ox = bx * 8;
				int lx0 = b3MaxInt( 0, x0 - ox );
				int lx1 = b3MinInt( 8, x1 - ox );
				bool fullX = ( lx0 == 0 && lx1 == 8 );

				int dIdx = b3VoxelDirIndex( data, bx, by, bz );
				uint16_t bIdx = data->directory[dIdx];
				bool isInteriorBrick = (unsigned)bx < (unsigned)data->brickCountX &&
									   (unsigned)by < (unsigned)data->brickCountY &&
									   (unsigned)bz < (unsigned)data->brickCountZ;
				bool fullBrickInterior = isInteriorBrick && ( ox + 8 <= data->cellCountX ) &&
										 ( oy + 8 <= data->cellCountY ) && ( oz + 8 <= data->cellCountZ );

				bool coverFull = fullX && fullY && fullZ;
				if ( !coverFull && !isInteriorBrick )
				{
					int vx0, vx1, vy0, vy1, vz0, vz1;
					b3VoxHaloValidRange( data->cellCountX, data->brickCountX, bx, &vx0, &vx1 );
					b3VoxHaloValidRange( data->cellCountY, data->brickCountY, by, &vy0, &vy1 );
					b3VoxHaloValidRange( data->cellCountZ, data->brickCountZ, bz, &vz0, &vz1 );
					coverFull = ( lx0 <= vx0 && lx1 >= vx1 && ly0 <= vy0 && ly1 >= vy1 && lz0 <= vz0 && lz1 >= vz1 );
				}

				if ( coverFull )
				{
					uint16_t target = solid ? B3_VOXEL_BRICK_FULL : B3_VOXEL_BRICK_EMPTY;
					if ( bIdx == target )
					{
						continue;
					}
					*anyChanged = true;
					*changedBx0 = b3MinInt( *changedBx0, bx - 1 );
					*changedBy0 = b3MinInt( *changedBy0, by - 1 );
					*changedBz0 = b3MinInt( *changedBz0, bz - 1 );
					*changedBx1 = b3MaxInt( *changedBx1, bx + 1 );
					*changedBy1 = b3MaxInt( *changedBy1, by + 1 );
					*changedBz1 = b3MaxInt( *changedBz1, bz + 1 );
					if ( isInteriorBrick )
					{
						if ( fullBrickInterior )
						{
							int oldCount = 0;
							if ( bIdx == B3_VOXEL_BRICK_FULL )
							{
								oldCount = 512;
							}
							else if ( bIdx >= 2u )
							{
								for ( int lz = 0; lz < 8; ++lz )
								{
									oldCount += b3PopCount64( data->bricks[bIdx].words[lz] );
								}
							}
							data->solidCellCount += ( solid ? 512 : 0 ) - oldCount;
						}
						else
						{
							int oldCount = 0;
							int newCount = 0;
							for ( int lz = 0; lz < 8; ++lz )
							{
								uint64_t im = b3VoxelInteriorSliceMask( data, bx, by, bz, lz );
								oldCount += b3PopCount64( data->bricks[bIdx].words[lz] & im );
								newCount += solid ? b3PopCount64( im ) : 0;
							}
							data->solidCellCount += newCount - oldCount;
						}
					}
					if ( bIdx >= 2u )
					{
						b3VoxFreePoolBrick( data, bIdx );
					}
					data->directory[dIdx] = target;
					continue;
				}

				if ( ( solid && bIdx == B3_VOXEL_BRICK_FULL ) || ( !solid && bIdx == B3_VOXEL_BRICK_EMPTY ) )
				{
					continue;
				}

				uint64_t xMask = ( lx1 - lx0 == 8 ) ? 0xFFULL : ( ( ( 1ULL << ( lx1 - lx0 ) ) - 1ULL ) << lx0 );
				uint64_t sliceMask = 0ULL;
				for ( int ly = ly0; ly < ly1; ++ly )
				{
					sliceMask |= xMask << ( ly << 3 );
				}

				bool allocated = false;
				if ( bIdx == B3_VOXEL_BRICK_EMPTY )
				{
					bIdx = b3VoxAllocPoolBrick( data, 0ULL );
					if ( bIdx == B3_VOXEL_BRICK_EMPTY )
					{
						continue;
					}
					data->directory[dIdx] = bIdx;
					allocated = true;
				}
				else if ( bIdx == B3_VOXEL_BRICK_FULL )
				{
					bIdx = b3VoxAllocPoolBrick( data, ~0ULL );
					if ( bIdx == B3_VOXEL_BRICK_EMPTY )
					{
						continue;
					}
					data->directory[dIdx] = bIdx;
					allocated = true;
				}

				b3VoxelBrick* b = data->bricks + bIdx;
				int delta = 0;
				bool changed = false;
				for ( int lz = lz0; lz < lz1; ++lz )
				{
					uint64_t oldW = b->words[lz];
					uint64_t newW = solid ? ( oldW | sliceMask ) : ( oldW & ~sliceMask );
					if ( newW != oldW )
					{
						changed = true;
						b->words[lz] = newW;
						if ( isInteriorBrick )
						{
							uint64_t im = fullBrickInterior ? ~0ULL : b3VoxelInteriorSliceMask( data, bx, by, bz, lz );
							delta += b3PopCount64( newW & im ) - b3PopCount64( oldW & im );
						}
					}
				}

				if ( changed )
				{
					*anyChanged = true;
					*changedBx0 = b3MinInt( *changedBx0, bx - ( lx0 == 0 ? 1 : 0 ) );
					*changedBy0 = b3MinInt( *changedBy0, by - ( ly0 == 0 ? 1 : 0 ) );
					*changedBz0 = b3MinInt( *changedBz0, bz - ( lz0 == 0 ? 1 : 0 ) );
					*changedBx1 = b3MaxInt( *changedBx1, bx + ( lx1 == 8 ? 1 : 0 ) );
					*changedBy1 = b3MaxInt( *changedBy1, by + ( ly1 == 8 ? 1 : 0 ) );
					*changedBz1 = b3MaxInt( *changedBz1, bz + ( lz1 == 8 ? 1 : 0 ) );
				}

				if ( isInteriorBrick && delta != 0 )
				{
					data->solidCellCount += delta;
				}

				bool allEmpty = isInteriorBrick ? b3VoxIsBrickEmpty( b ) : b3VoxHaloMatches( data, bx, by, bz, b, false );
				bool allFull = !allEmpty && ( isInteriorBrick ? b3VoxIsBrickFull( b ) : b3VoxHaloMatches( data, bx, by, bz, b, true ) );
				if ( allEmpty )
				{
					b3VoxFreePoolBrick( data, bIdx );
					data->directory[dIdx] = B3_VOXEL_BRICK_EMPTY;
				}
				else if ( allFull )
				{
					b3VoxFreePoolBrick( data, bIdx );
					data->directory[dIdx] = B3_VOXEL_BRICK_FULL;
				}
				else if ( allocated && !changed )
				{
					B3_ASSERT( false );
				}
			}
		}
	}
}

static void b3VoxFinishFillBoxes( b3VoxelData* data, bool anyChanged, int changedBx0, int changedBy0, int changedBz0,
								  int changedBx1, int changedBy1, int changedBz1 )
{
	if ( !anyChanged )
	{
		return;
	}
	int rbx0 = b3MaxInt( 0, changedBx0 );
	int rby0 = b3MaxInt( 0, changedBy0 );
	int rbz0 = b3MaxInt( 0, changedBz0 );
	int rbx1 = b3MinInt( data->brickCountX - 1, changedBx1 );
	int rby1 = b3MinInt( data->brickCountY - 1, changedBy1 );
	int rbz1 = b3MinInt( data->brickCountZ - 1, changedBz1 );
	for ( int bz = rbz0; bz <= rbz1; ++bz )
	{
		for ( int by = rby0; by <= rby1; ++by )
		{
			for ( int bx = rbx0; bx <= rbx1; ++bx )
			{
				b3VoxUpdateBrickFlags( data, bx, by, bz );
			}
		}
	}
	b3VoxRecomputeTightAABB( data );
}

void b3VoxelData_FillBox( b3VoxelData* data, int x0, int y0, int z0, int x1, int y1, int z1, bool solid )
{
	if ( data == NULL )
	{
		return;
	}
	B3_CHECK_INPUT( data->version == B3_VOXEL_VERSION );

	bool anyChanged = false;
	int changedBx0 = data->brickCountX, changedBy0 = data->brickCountY, changedBz0 = data->brickCountZ;
	int changedBx1 = -1, changedBy1 = -1, changedBz1 = -1;
	b3VoxFillBoxRange( data, x0, y0, z0, x1, y1, z1, solid, &anyChanged, &changedBx0, &changedBy0, &changedBz0,
					   &changedBx1, &changedBy1, &changedBz1 );
	b3VoxFinishFillBoxes( data, anyChanged, changedBx0, changedBy0, changedBz0, changedBx1, changedBy1, changedBz1 );
}

void b3VoxelData_FillBoxes( b3VoxelData* data, const b3VoxelBox* boxes, int count )
{
	if ( data == NULL || boxes == NULL || count <= 0 )
	{
		return;
	}
	B3_CHECK_INPUT( data->version == B3_VOXEL_VERSION );

	bool anyChanged = false;
	int changedBx0 = data->brickCountX, changedBy0 = data->brickCountY, changedBz0 = data->brickCountZ;
	int changedBx1 = -1, changedBy1 = -1, changedBz1 = -1;
	for ( int i = 0; i < count; ++i )
	{
		const b3VoxelBox* b = boxes + i;
		b3VoxFillBoxRange( data, (int)b->x0, (int)b->y0, (int)b->z0, (int)b->x1, (int)b->y1, (int)b->z1,
						   b->solid != 0u, &anyChanged, &changedBx0, &changedBy0, &changedBz0, &changedBx1,
						   &changedBy1, &changedBz1 );
	}
	b3VoxFinishFillBoxes( data, anyChanged, changedBx0, changedBy0, changedBz0, changedBx1, changedBy1, changedBz1 );
}

bool b3VoxelData_GetCell( const b3VoxelData* data, int x, int y, int z )
{
	if ( data == NULL )
	{
		return false;
	}
	return b3VoxelGetCellHalo( data, x, y, z );
}

uint8_t b3VoxelData_GetExposedFaces( const b3VoxelData* data, int x, int y, int z )
{
	if ( data == NULL || !b3VoxelGetCellInterior( data, x, y, z ) )
	{
		return 0u;
	}
	return b3VoxelCellExposedMaskFast( data, x, y, z );
}

int32_t b3PackVoxelHit( const b3VoxelData* data, int x, int y, int z, int faceCode )
{
	if ( data == NULL )
	{
		return -1;
	}
	if ( (unsigned)x >= (unsigned)data->cellCountX || (unsigned)y >= (unsigned)data->cellCountY ||
		 (unsigned)z >= (unsigned)data->cellCountZ || (unsigned)faceCode > 7u )
	{
		return -1;
	}
	int64_t linear = ( (int64_t)z * data->cellCountY + y ) * data->cellCountX + x;
	if ( linear < 0 || linear >= (int64_t)B3_VOXEL_MAX_CELLS )
	{
		return -1;
	}
	return (int32_t)( ( linear << 3 ) | ( faceCode & 7 ) );
}

bool b3UnpackVoxelHit( const b3VoxelData* data, int32_t packed, int* x, int* y, int* z, int* faceCode )
{
	if ( data == NULL || packed < 0 )
	{
		return false;
	}
	int64_t linear = (int64_t)( packed >> 3 );
	int64_t total = (int64_t)data->cellCountX * data->cellCountY * data->cellCountZ;
	if ( linear >= total )
	{
		return false;
	}
	int nx = data->cellCountX;
	int ny = data->cellCountY;
	int ix = (int)( linear % nx );
	int64_t t = linear / nx;
	int iy = (int)( t % ny );
	int iz = (int)( t / ny );
	if ( x != NULL )
	{
		*x = ix;
	}
	if ( y != NULL )
	{
		*y = iy;
	}
	if ( z != NULL )
	{
		*z = iz;
	}
	if ( faceCode != NULL )
	{
		*faceCode = packed & 7;
	}
	return true;
}

b3MassData b3ComputeVoxelMass( const b3VoxelData* data, float density )
{
	b3MassData result = { 0 };
	if ( data == NULL || data->solidCellCount <= 0 || density <= 0.0f )
	{
		return result;
	}

	double sumU = 0.0, sumV = 0.0, sumW = 0.0;
	double sumUU = 0.0, sumVV = 0.0, sumWW = 0.0;
	double sumUV = 0.0, sumUW = 0.0, sumVW = 0.0;
	uint64_t totalCount = 0ULL;

	int bxy = data->brickCountX * data->brickCountY;
	for ( int wIdx = 0; wIdx < data->maskWordCount; ++wIdx )
	{
		uint64_t bits = data->solidBricks[wIdx];
		while ( bits != 0ULL )
		{
			int bit = (int)b3CTZ64( bits );
			bits &= bits - 1ULL;
			int bLinear = ( wIdx << 6 ) + bit;
			int bz = bLinear / bxy;
			int rem = bLinear - bz * bxy;
			int by = rem / data->brickCountX;
			int bx = rem - by * data->brickCountX;

			int ox = bx << 3;
			int oy = by << 3;
			int oz = bz << 3;
			uint16_t bIdx = data->directory[b3VoxelDirIndex( data, bx, by, bz )];
			bool fullInterior = ( ox + 8 <= data->cellCountX ) && ( oy + 8 <= data->cellCountY ) &&
								( oz + 8 <= data->cellCountZ );

			uint64_t cnt, sx, sy, sz, sxx, syy, szz, sxy, sxz, syz;
			if ( bIdx == B3_VOXEL_BRICK_FULL && fullInterior )
			{
				cnt = 512ULL;
				sx = 4096ULL;
				sy = 4096ULL;
				sz = 4096ULL;
				sxx = 43520ULL;
				syy = 43520ULL;
				szz = 43520ULL;
				sxy = 32768ULL;
				sxz = 32768ULL;
				syz = 32768ULL;
			}
			else
			{
				cnt = sx = sy = sz = sxx = syy = szz = sxy = sxz = syz = 0ULL;
				const b3VoxelBrick* b = data->bricks + bIdx;
				for ( int lz = 0; lz < 8; ++lz )
				{
					uint64_t slice = fullInterior ? b->words[lz] : ( b->words[lz] & b3VoxelInteriorSliceMask( data, bx, by, bz, lz ) );
					if ( slice == 0ULL )
					{
						continue;
					}
					uint64_t w = (uint64_t)( 2 * lz + 1 );
					uint64_t zCnt = 0ULL, zSx = 0ULL, zSy = 0ULL, zSxx = 0ULL, zSyy = 0ULL, zSxy = 0ULL;
					for ( int ly = 0; ly < 8; ++ly )
					{
						uint8_t row = (uint8_t)( ( slice >> ( ly << 3 ) ) & 0xFFULL );
						if ( row == 0u )
						{
							continue;
						}
						uint64_t rCnt = b3_voxPop8[row];
						uint64_t rSx = b3_voxSumX8[row];
						uint64_t rSxx = b3_voxSumX2_8[row];
						uint64_t v = (uint64_t)( 2 * ly + 1 );

						zCnt += rCnt;
						zSx += rSx;
						zSy += v * rCnt;
						zSxx += rSxx;
						zSyy += v * v * rCnt;
						zSxy += v * rSx;
					}
					cnt += zCnt;
					sx += zSx;
					sy += zSy;
					sz += w * zCnt;
					sxx += zSxx;
					syy += zSyy;
					szz += w * w * zCnt;
					sxy += zSxy;
					sxz += w * zSx;
					syz += w * zSy;
				}
			}

			if ( cnt == 0ULL )
			{
				continue;
			}

			double c = (double)cnt;
			double tx = (double)( 2 * ox );
			double ty = (double)( 2 * oy );
			double tz = (double)( 2 * oz );
			double dsx = (double)sx;
			double dsy = (double)sy;
			double dsz = (double)sz;

			totalCount += cnt;
			sumU += tx * c + dsx;
			sumV += ty * c + dsy;
			sumW += tz * c + dsz;
			sumUU += tx * tx * c + 2.0 * tx * dsx + (double)sxx;
			sumVV += ty * ty * c + 2.0 * ty * dsy + (double)syy;
			sumWW += tz * tz * c + 2.0 * tz * dsz + (double)szz;
			sumUV += tx * ty * c + tx * dsy + ty * dsx + (double)sxy;
			sumUW += tx * tz * c + tx * dsz + tz * dsx + (double)sxz;
			sumVW += ty * tz * c + ty * dsz + tz * dsy + (double)syz;
		}
	}

	if ( totalCount == 0ULL )
	{
		return result;
	}

	double h = (double)data->cellSize;
	double s = 0.5 * h;
	double s2 = s * s;
	double invN = 1.0 / (double)totalCount;
	double n = (double)totalCount;
	double cellMass = (double)density * h * h * h;

	double meanU = sumU * invN;
	double meanV = sumV * invN;
	double meanW = sumW * invN;

	double rawVarXX = s2 * ( sumUU - sumU * meanU );
	double rawVarYY = s2 * ( sumVV - sumV * meanV );
	double rawVarZZ = s2 * ( sumWW - sumW * meanW );
	double varXX = rawVarXX > 0.0 ? rawVarXX : 0.0;
	double varYY = rawVarYY > 0.0 ? rawVarYY : 0.0;
	double varZZ = rawVarZZ > 0.0 ? rawVarZZ : 0.0;
	double covXY = s2 * ( sumUV - sumU * meanV );
	double covXZ = s2 * ( sumUW - sumU * meanW );
	double covYZ = s2 * ( sumVW - sumV * meanW );
	double selfI = n * h * h / 6.0;

	double ixx = cellMass * ( selfI + varYY + varZZ );
	double iyy = cellMass * ( selfI + varXX + varZZ );
	double izz = cellMass * ( selfI + varXX + varYY );
	double ixy = -cellMass * covXY;
	double ixz = -cellMass * covXZ;
	double iyz = -cellMass * covYZ;

	result.mass = (float)( n * cellMass );
	result.center = (b3Vec3){
		(float)( (double)data->origin.x + s * meanU ),
		(float)( (double)data->origin.y + s * meanV ),
		(float)( (double)data->origin.z + s * meanW ),
	};
	result.inertia.cx = (b3Vec3){ (float)ixx, (float)ixy, (float)ixz };
	result.inertia.cy = (b3Vec3){ (float)ixy, (float)iyy, (float)iyz };
	result.inertia.cz = (b3Vec3){ (float)ixz, (float)iyz, (float)izz };
	return result;
}

b3AABB b3ComputeVoxelAABB( const b3VoxelData* data, b3Transform transform )
{
	if ( data == NULL || data->solidCellCount <= 0 )
	{
		return (b3AABB){ transform.p, transform.p };
	}

	b3AABB local = data->tightLocalAABB;
	b3Vec3 center = b3AABB_Center( local );
	b3Vec3 extents = b3AABB_Extents( local );
	b3Matrix3 r = b3MakeMatrixFromQuat( transform.q );
	b3Vec3 wc = b3Add( transform.p, b3MulMV( r, center ) );
	b3Vec3 we = {
		b3AbsFloat( r.cx.x ) * extents.x + b3AbsFloat( r.cy.x ) * extents.y + b3AbsFloat( r.cz.x ) * extents.z,
		b3AbsFloat( r.cx.y ) * extents.x + b3AbsFloat( r.cy.y ) * extents.y + b3AbsFloat( r.cz.y ) * extents.z,
		b3AbsFloat( r.cx.z ) * extents.x + b3AbsFloat( r.cy.z ) * extents.y + b3AbsFloat( r.cz.z ) * extents.z,
	};
	return (b3AABB){ b3Sub( wc, we ), b3Add( wc, we ) };
}

