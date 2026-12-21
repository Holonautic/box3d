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

b3Vec3 b3VoxelClosestPointOnAABB( b3AABB box, b3Vec3 p )
{
	return (b3Vec3){
		b3ClampFloat( p.x, box.lowerBound.x, box.upperBound.x ),
		b3ClampFloat( p.y, box.lowerBound.y, box.upperBound.y ),
		b3ClampFloat( p.z, box.lowerBound.z, box.upperBound.z ),
	};
}

static float b3VoxSegmentSegmentDistSq( b3Vec3 p1, b3Vec3 q1, b3Vec3 p2, b3Vec3 q2, b3Vec3* c1, b3Vec3* c2 )
{
	b3Vec3 d1 = b3Sub( q1, p1 );
	b3Vec3 d2 = b3Sub( q2, p2 );
	b3Vec3 r = b3Sub( p1, p2 );
	float a = b3Dot( d1, d1 );
	float e = b3Dot( d2, d2 );
	float f = b3Dot( d2, r );
	float s = 0.0f;
	float t = 0.0f;

	if ( a <= 1.0e-12f && e <= 1.0e-12f )
	{
		*c1 = p1;
		*c2 = p2;
		return b3DistanceSquared( p1, p2 );
	}
	if ( a <= 1.0e-12f )
	{
		s = 0.0f;
		t = b3ClampFloat( f / e, 0.0f, 1.0f );
	}
	else
	{
		float c = b3Dot( d1, r );
		if ( e <= 1.0e-12f )
		{
			t = 0.0f;
			s = b3ClampFloat( -c / a, 0.0f, 1.0f );
		}
		else
		{
			float b = b3Dot( d1, d2 );
			float denom = a * e - b * b;
			if ( denom > 1.0e-12f * a * e )
			{
				s = b3ClampFloat( ( b * f - c * e ) / denom, 0.0f, 1.0f );
			}
			else
			{
				s = 0.0f;
			}
			t = ( b * s + f ) / e;
			if ( t < 0.0f )
			{
				t = 0.0f;
				s = b3ClampFloat( -c / a, 0.0f, 1.0f );
			}
			else if ( t > 1.0f )
			{
				t = 1.0f;
				s = b3ClampFloat( ( b - c ) / a, 0.0f, 1.0f );
			}
		}
	}

	*c1 = b3MulAdd( p1, s, d1 );
	*c2 = b3MulAdd( p2, t, d2 );
	return b3DistanceSquared( *c1, *c2 );
}

static bool b3VoxSlabSegmentHit( b3AABB box, b3Vec3 p1, b3Vec3 d, float maxT, float* outT, int* outFace )
{
	float tMin = 0.0f;
	float tMax = maxT;
	int hitFace = b3_voxelFaceCornerOrInterior;

	const float* lo = &box.lowerBound.x;
	const float* hi = &box.upperBound.x;
	const float* o = &p1.x;
	const float* dv = &d.x;

	for ( int axis = 0; axis < 3; ++axis )
	{
		if ( b3AbsFloat( dv[axis] ) < 1.0e-12f )
		{
			if ( o[axis] < lo[axis] || o[axis] > hi[axis] )
			{
				return false;
			}
		}
		else
		{
			float inv = 1.0f / dv[axis];
			float t1 = ( lo[axis] - o[axis] ) * inv;
			float t2 = ( hi[axis] - o[axis] ) * inv;
			int fEnter = axis * 2 + 1; // -X, -Y, -Z
			if ( t1 > t2 )
			{
				float tmp = t1;
				t1 = t2;
				t2 = tmp;
				fEnter = axis * 2; // +X, +Y, +Z
			}
			if ( t1 > tMin )
			{
				tMin = t1;
				hitFace = fEnter;
			}
			if ( t2 < tMax )
			{
				tMax = t2;
			}
			if ( tMin > tMax )
			{
				return false;
			}
		}
	}

	*outT = tMin;
	*outFace = hitFace;
	return true;
}

float b3VoxelSegmentToAABB( b3Vec3 p1, b3Vec3 p2, b3AABB box, b3Vec3* outSeg, b3Vec3* outBox )
{
	b3Vec3 d = b3Sub( p2, p1 );
	float tHit = 0.0f;
	int face = 0;
	if ( b3VoxSlabSegmentHit( box, p1, d, 1.0f, &tHit, &face ) )
	{
		b3Vec3 hp = b3MulAdd( p1, tHit, d );
		*outSeg = hp;
		*outBox = hp;
		return 0.0f;
	}

	// Candidate 1 & 2: endpoints projected to box.
	b3Vec3 bestS = p1;
	b3Vec3 bestB = b3VoxelClosestPointOnAABB( box, p1 );
	float bestD2 = b3DistanceSquared( bestS, bestB );

	b3Vec3 b2 = b3VoxelClosestPointOnAABB( box, p2 );
	float d2 = b3DistanceSquared( p2, b2 );
	if ( d2 < bestD2 )
	{
		bestD2 = d2;
		bestS = p2;
		bestB = b2;
	}

	// Candidate 3..14: closest pair to the 12 edges of the box.
	b3Vec3 lo = box.lowerBound;
	b3Vec3 hi = box.upperBound;
	const b3Vec3 corners[8] = {
		{ lo.x, lo.y, lo.z }, { hi.x, lo.y, lo.z }, { lo.x, hi.y, lo.z }, { hi.x, hi.y, lo.z },
		{ lo.x, lo.y, hi.z }, { hi.x, lo.y, hi.z }, { lo.x, hi.y, hi.z }, { hi.x, hi.y, hi.z },
	};
	static const uint8_t edges[12][2] = {
		{ 0, 1 }, { 2, 3 }, { 4, 5 }, { 6, 7 }, // X
		{ 0, 2 }, { 1, 3 }, { 4, 6 }, { 5, 7 }, // Y
		{ 0, 4 }, { 1, 5 }, { 2, 6 }, { 3, 7 }, // Z
	};

	for ( int e = 0; e < 12; ++e )
	{
		b3Vec3 c1, c2;
		float ed2 = b3VoxSegmentSegmentDistSq( p1, p2, corners[edges[e][0]], corners[edges[e][1]], &c1, &c2 );
		if ( ed2 < bestD2 )
		{
			bestD2 = ed2;
			bestS = c1;
			bestB = c2;
		}
	}

	*outSeg = bestS;
	*outBox = bestB;
	return sqrtf( bestD2 );
}

// Neighbor-masked Voronoi feature check for a cell clamped direction (sx, sy, sz) in {-1, 0, +1}.
bool b3VoxelVoronoiActive( const b3VoxelData* data, int ix, int iy, int iz, uint8_t fmask, int sx, int sy, int sz )
{
	if ( sx > 0 && ( fmask & B3_VOXEL_MASK_POS_X ) == 0u )
	{
		return false;
	}
	if ( sx < 0 && ( fmask & B3_VOXEL_MASK_NEG_X ) == 0u )
	{
		return false;
	}
	if ( sy > 0 && ( fmask & B3_VOXEL_MASK_POS_Y ) == 0u )
	{
		return false;
	}
	if ( sy < 0 && ( fmask & B3_VOXEL_MASK_NEG_Y ) == 0u )
	{
		return false;
	}
	if ( sz > 0 && ( fmask & B3_VOXEL_MASK_POS_Z ) == 0u )
	{
		return false;
	}
	if ( sz < 0 && ( fmask & B3_VOXEL_MASK_NEG_Z ) == 0u )
	{
		return false;
	}

	int active = ( sx != 0 ) + ( sy != 0 ) + ( sz != 0 );
	if ( active <= 1 )
	{
		return active == 1;
	}

	// Suppress concave 90-degree inner edges.
	if ( sx != 0 && sy != 0 && b3VoxelGetCellHalo( data, ix + sx, iy + sy, iz ) )
	{
		return false;
	}
	if ( sx != 0 && sz != 0 && b3VoxelGetCellHalo( data, ix + sx, iy, iz + sz ) )
	{
		return false;
	}
	if ( sy != 0 && sz != 0 && b3VoxelGetCellHalo( data, ix, iy + sy, iz + sz ) )
	{
		return false;
	}

	// Suppress concave outer corners.
	if ( active == 3 && b3VoxelGetCellHalo( data, ix + sx, iy + sy, iz + sz ) )
	{
		return false;
	}
	return true;
}

// Compute shortest escape direction out of a solid interior cell (bounded shell search + grid boundary fallback).
bool b3VoxelFindEscape( const b3VoxelData* data, b3Vec3 localPoint, b3Vec3* outNormal, float* outDist, int* outX, int* outY,
						int* outZ )
{
	float h = data->cellSize;
	float invH = data->invCellSize;
	int px = (int)floorf( ( localPoint.x - data->origin.x ) * invH );
	int py = (int)floorf( ( localPoint.y - data->origin.y ) * invH );
	int pz = (int)floorf( ( localPoint.z - data->origin.z ) * invH );

	if ( (unsigned)px >= (unsigned)data->cellCountX || (unsigned)py >= (unsigned)data->cellCountY ||
		 (unsigned)pz >= (unsigned)data->cellCountZ )
	{
		return false;
	}
	if ( !b3VoxelBitTest( data->solidBricks, b3VoxelBrickBitIndex( data, px >> 3, py >> 3, pz >> 3 ) ) )
	{
		return false;
	}
	if ( !b3VoxelGetCellInterior( data, px, py, pz ) )
	{
		return false;
	}

	// Nearest empty neighbor along the 6 cardinal axes (fast exact push-out for buried bodies).
	float bestDist = FLT_MAX;
	int bestDir = b3_voxelFacePosY;
	int bestX = px;
	int bestY = py;
	int bestZ = pz;

	static const int dirs[6][3] = {
		{ 1, 0, 0 }, { -1, 0, 0 }, { 0, 1, 0 }, { 0, -1, 0 }, { 0, 0, 1 }, { 0, 0, -1 },
	};
	int maxSteps = 16;
	float relX = ( localPoint.x - data->origin.x ) - (float)px * h;
	float relY = ( localPoint.y - data->origin.y ) - (float)py * h;
	float relZ = ( localPoint.z - data->origin.z ) - (float)pz * h;
	float firstDist[6] = { h - relX, relX, h - relY, relY, h - relZ, relZ };

	for ( int d = 0; d < 6; ++d )
	{
		int dx = dirs[d][0];
		int dy = dirs[d][1];
		int dz = dirs[d][2];
		for ( int s = 1; s <= maxSteps; ++s )
		{
			int cx = px + dx * s;
			int cy = py + dy * s;
			int cz = pz + dz * s;
			bool empty = !b3VoxelGetCellHalo( data, cx, cy, cz );
			if ( empty )
			{
				float dist = firstDist[d] + (float)( s - 1 ) * h;
				if ( dist < bestDist )
				{
					bestDist = dist;
					bestDir = d;
					bestX = px + dx * ( s - 1 );
					bestY = py + dy * ( s - 1 );
					bestZ = pz + dz * ( s - 1 );
				}
				break;
			}
		}
	}

	if ( bestDist == FLT_MAX )
	{
		// Deeply buried beyond maxSteps: escape toward nearest interior grid face.
		float boundDists[6] = {
			(float)( data->cellCountX - px ) * h - relX, (float)px * h + relX,
			(float)( data->cellCountY - py ) * h - relY, (float)py * h + relY,
			(float)( data->cellCountZ - pz ) * h - relZ, (float)pz * h + relZ,
		};
		for ( int d = 0; d < 6; ++d )
		{
			if ( boundDists[d] < bestDist )
			{
				bestDist = boundDists[d];
				bestDir = d;
			}
		}
	}

	*outNormal = b3_voxelFaceNormals[bestDir];
	*outDist = b3MaxFloat( 0.0f, bestDist );
	*outX = b3ClampInt( bestX, 0, data->cellCountX - 1 );
	*outY = b3ClampInt( bestY, 0, data->cellCountY - 1 );
	*outZ = b3ClampInt( bestZ, 0, data->cellCountZ - 1 );
	return true;
}

// Two-level hierarchical 3D-DDA raycast (solidBricks -> brick bits).
b3CastOutput b3RayCastVoxel( const b3VoxelData* data, const b3RayCastInput* input )
{
	b3CastOutput output = { 0 };
	output.materialIndex = -1;
	if ( data == NULL || data->solidCellCount <= 0 || input == NULL || !b3IsValidRay( input ) )
	{
		return output;
	}

	float h = data->cellSize;
	float invH = data->invCellSize;
	b3Vec3 o = {
		( input->origin.x - data->origin.x ) * invH,
		( input->origin.y - data->origin.y ) * invH,
		( input->origin.z - data->origin.z ) * invH,
	};
	b3Vec3 d = b3MulSV( invH, input->translation );
	float nx = (float)data->cellCountX;
	float ny = (float)data->cellCountY;
	float nz = (float)data->cellCountZ;

	float dLenSq = b3Dot( d, d );
	if ( dLenSq <= 1.0e-12f )
	{
		int ix = (int)floorf( o.x );
		int iy = (int)floorf( o.y );
		int iz = (int)floorf( o.z );
		if ( b3VoxelGetCellInterior( data, ix, iy, iz ) )
		{
			output.hit = true;
			output.fraction = 0.0f;
			output.point = input->origin;
			output.normal = b3Vec3_zero;
			output.triangleIndex = b3PackVoxelHit( data, ix, iy, iz, b3_voxelFaceCornerOrInterior );
			output.materialIndex = (int)b3VoxelGetBrickMaterial( data, b3VoxelDirIndex( data, ix >> 3, iy >> 3, iz >> 3 ) );
		}
		return output;
	}

	// Slab clip ray against interior cell domain [0, Nx] x [0, Ny] x [0, Nz].
	b3AABB gridBox = { { 0.0f, 0.0f, 0.0f }, { nx, ny, nz } };
	float tEnter = 0.0f;
	float tExit = input->maxFraction;
	int entryFace = b3_voxelFaceCornerOrInterior;

	const float* lo = &gridBox.lowerBound.x;
	const float* hi = &gridBox.upperBound.x;
	const float* oa = &o.x;
	const float* da = &d.x;
	float invD[3];
	int step[3];
	float tDeltaCell[3];

	for ( int a = 0; a < 3; ++a )
	{
		if ( b3AbsFloat( da[a] ) < 1.0e-12f )
		{
			if ( oa[a] < lo[a] || oa[a] > hi[a] )
			{
				return output;
			}
			invD[a] = 0.0f;
			step[a] = 0;
			tDeltaCell[a] = FLT_MAX;
		}
		else
		{
			invD[a] = 1.0f / da[a];
			step[a] = da[a] > 0.0f ? 1 : -1;
			tDeltaCell[a] = b3AbsFloat( invD[a] );
			float t1 = ( lo[a] - oa[a] ) * invD[a];
			float t2 = ( hi[a] - oa[a] ) * invD[a];
			int fEnter = a * 2 + 1;
			if ( t1 > t2 )
			{
				float tmp = t1;
				t1 = t2;
				t2 = tmp;
				fEnter = a * 2;
			}
			if ( t1 > tEnter )
			{
				tEnter = t1;
				entryFace = fEnter;
			}
			if ( t2 < tExit )
			{
				tExit = t2;
			}
			if ( tEnter > tExit )
			{
				return output;
			}
		}
	}

	b3Vec3 pStart = b3MulAdd( o, tEnter, d );
	int origIx = (int)floorf( o.x );
	int origIy = (int)floorf( o.y );
	int origIz = (int)floorf( o.z );
	bool origInGrid = (unsigned)origIx < (unsigned)data->cellCountX &&
					  (unsigned)origIy < (unsigned)data->cellCountY &&
					  (unsigned)origIz < (unsigned)data->cellCountZ;

	// Exact t = 0 solid interior start (test unclamped origin so upper grid border never falsely hits).
	if ( tEnter == 0.0f && origInGrid && b3VoxelGetCellInterior( data, origIx, origIy, origIz ) )
	{
		output.hit = true;
		output.fraction = 0.0f;
		output.point = input->origin;
		output.normal = b3MulSV( -1.0f / sqrtf( dLenSq ), d );
		output.triangleIndex = b3PackVoxelHit( data, origIx, origIy, origIz, b3_voxelFaceCornerOrInterior );
		output.materialIndex = (int)b3VoxelGetBrickMaterial( data, b3VoxelDirIndex( data, origIx >> 3, origIy >> 3, origIz >> 3 ) );
		return output;
	}
	if ( tEnter == tExit && tEnter == 0.0f && !origInGrid )
	{
		return output;
	}

	int ix = b3ClampInt( (int)floorf( pStart.x ), 0, data->cellCountX - 1 );
	int iy = b3ClampInt( (int)floorf( pStart.y ), 0, data->cellCountY - 1 );
	int iz = b3ClampInt( (int)floorf( pStart.z ), 0, data->cellCountZ - 1 );

	int bx = ix >> 3;
	int by = iy >> 3;
	int bz = iz >> 3;

	float tMaxBrick[3];
	float tDeltaBrick[3];
	for ( int a = 0; a < 3; ++a )
	{
		if ( step[a] == 0 )
		{
			tMaxBrick[a] = FLT_MAX;
			tDeltaBrick[a] = FLT_MAX;
		}
		else
		{
			int bCoord = ( a == 0 ) ? bx : ( ( a == 1 ) ? by : bz );
			float bBound = (float)( ( bCoord + ( step[a] > 0 ? 1 : 0 ) ) << 3 );
			tMaxBrick[a] = ( bBound - oa[a] ) * invD[a];
			tDeltaBrick[a] = 8.0f * tDeltaCell[a];
		}
	}

	float tCurr = tEnter;
	int curFace = entryFace;
	int iterations = 0;

	while ( bx >= 0 && bx < data->brickCountX && by >= 0 && by < data->brickCountY && bz >= 0 && bz < data->brickCountZ &&
			tCurr <= tExit )
	{
		++iterations;
		int bitIdx = b3VoxelBrickBitIndex( data, bx, by, bz );
		if ( b3VoxelBitTest( data->solidBricks, bitIdx ) )
		{
			int dIdx = b3VoxelDirIndex( data, bx, by, bz );
			uint16_t bIdx = data->directory[dIdx];
			bool fullInterior = ( bx * 8 + 8 <= data->cellCountX ) && ( by * 8 + 8 <= data->cellCountY ) &&
								( bz * 8 + 8 <= data->cellCountZ );

			if ( bIdx == B3_VOXEL_BRICK_FULL && fullInterior )
			{
				b3Vec3 pe = b3MulAdd( o, tCurr, d );
				int hx = b3ClampInt( (int)floorf( pe.x ), bx * 8, bx * 8 + 7 );
				int hy = b3ClampInt( (int)floorf( pe.y ), by * 8, by * 8 + 7 );
				int hz = b3ClampInt( (int)floorf( pe.z ), bz * 8, bz * 8 + 7 );
				output.hit = true;
				output.fraction = tCurr;
				output.point = b3MulAdd( input->origin, tCurr, input->translation );
				output.normal = curFace < 6 ? b3_voxelFaceNormals[curFace] : b3MulSV( -1.0f / sqrtf( dLenSq ), d );
				output.triangleIndex = b3PackVoxelHit( data, hx, hy, hz, curFace );
				output.materialIndex = (int)b3VoxelGetBrickMaterial( data, dIdx );
				output.iterations = iterations;
				return output;
			}

			// Inner 8x8x8 bit-DDA.
			b3Vec3 pBrick = b3MulAdd( o, tCurr, d );
			int lx = b3ClampInt( (int)floorf( pBrick.x ) - ( bx << 3 ), 0, 7 );
			int ly = b3ClampInt( (int)floorf( pBrick.y ) - ( by << 3 ), 0, 7 );
			int lz = b3ClampInt( (int)floorf( pBrick.z ) - ( bz << 3 ), 0, 7 );

			float tMaxCell[3];
			for ( int a = 0; a < 3; ++a )
			{
				if ( step[a] == 0 )
				{
					tMaxCell[a] = FLT_MAX;
				}
				else
				{
					int cGlobal = ( a == 0 ) ? ( ( bx << 3 ) + lx ) : ( ( a == 1 ) ? ( ( by << 3 ) + ly ) : ( ( bz << 3 ) + lz ) );
					float cBound = (float)( cGlobal + ( step[a] > 0 ? 1 : 0 ) );
					tMaxCell[a] = ( cBound - oa[a] ) * invD[a];
				}
			}

			const b3VoxelBrick* brick = data->bricks + bIdx;
			float tInner = tCurr;
			int innerFace = curFace;
			while ( (unsigned)lx < 8u && (unsigned)ly < 8u && (unsigned)lz < 8u && tInner <= tExit )
			{
				int gx = ( bx << 3 ) + lx;
				int gy = ( by << 3 ) + ly;
				int gz = ( bz << 3 ) + lz;
				if ( (unsigned)gx < (unsigned)data->cellCountX && (unsigned)gy < (unsigned)data->cellCountY &&
					 (unsigned)gz < (unsigned)data->cellCountZ &&
					 ( ( brick->words[lz] >> ( ( ly << 3 ) | lx ) ) & 1ULL ) != 0ULL )
				{
					output.hit = true;
					output.fraction = tInner;
					output.point = b3MulAdd( input->origin, tInner, input->translation );
					output.normal = innerFace < 6 ? b3_voxelFaceNormals[innerFace] : b3MulSV( -1.0f / sqrtf( dLenSq ), d );
					output.triangleIndex = b3PackVoxelHit( data, gx, gy, gz, innerFace );
					output.materialIndex = (int)b3VoxelGetBrickMaterial( data, dIdx );
					output.iterations = iterations;
					return output;
				}

				if ( tMaxCell[0] <= tMaxCell[1] && tMaxCell[0] <= tMaxCell[2] )
				{
					tInner = tMaxCell[0];
					tMaxCell[0] += tDeltaCell[0];
					lx += step[0];
					innerFace = step[0] > 0 ? b3_voxelFaceNegX : b3_voxelFacePosX;
				}
				else if ( tMaxCell[1] <= tMaxCell[2] )
				{
					tInner = tMaxCell[1];
					tMaxCell[1] += tDeltaCell[1];
					ly += step[1];
					innerFace = step[1] > 0 ? b3_voxelFaceNegY : b3_voxelFacePosY;
				}
				else
				{
					tInner = tMaxCell[2];
					tMaxCell[2] += tDeltaCell[2];
					lz += step[2];
					innerFace = step[2] > 0 ? b3_voxelFaceNegZ : b3_voxelFacePosZ;
				}
			}
		}

		if ( tMaxBrick[0] <= tMaxBrick[1] && tMaxBrick[0] <= tMaxBrick[2] )
		{
			tCurr = tMaxBrick[0];
			tMaxBrick[0] += tDeltaBrick[0];
			bx += step[0];
			curFace = step[0] > 0 ? b3_voxelFaceNegX : b3_voxelFacePosX;
		}
		else if ( tMaxBrick[1] <= tMaxBrick[2] )
		{
			tCurr = tMaxBrick[1];
			tMaxBrick[1] += tDeltaBrick[1];
			by += step[1];
			curFace = step[1] > 0 ? b3_voxelFaceNegY : b3_voxelFacePosY;
		}
		else
		{
			tCurr = tMaxBrick[2];
			tMaxBrick[2] += tDeltaBrick[2];
			bz += step[2];
			curFace = step[2] > 0 ? b3_voxelFaceNegZ : b3_voxelFacePosZ;
		}
	}

	B3_UNUSED( h );
	output.iterations = iterations;
	return output;
}

static bool b3VoxProxyOverlapsBoxAt( const b3ShapeProxy* proxy, b3AABB box, b3Vec3* outPoint )
{
	float r = proxy->radius;
	if ( proxy->count == 1 )
	{
		b3Vec3 c = b3VoxelClosestPointOnAABB( box, proxy->points[0] );
		if ( b3DistanceSquared( proxy->points[0], c ) <= r * r )
		{
			if ( outPoint != NULL )
			{
				*outPoint = c;
			}
			return true;
		}
		return false;
	}
	if ( proxy->count == 2 )
	{
		b3Vec3 sPt, bPt;
		float dist = b3VoxelSegmentToAABB( proxy->points[0], proxy->points[1], box, &sPt, &bPt );
		if ( dist <= r )
		{
			if ( outPoint != NULL )
			{
				*outPoint = bPt;
			}
			return true;
		}
		return false;
	}

	b3Vec3 lo = box.lowerBound;
	b3Vec3 hi = box.upperBound;
	b3Vec3 corners[8] = {
		{ lo.x, lo.y, lo.z }, { hi.x, lo.y, lo.z }, { lo.x, hi.y, lo.z }, { hi.x, hi.y, lo.z },
		{ lo.x, lo.y, hi.z }, { hi.x, lo.y, hi.z }, { lo.x, hi.y, hi.z }, { hi.x, hi.y, hi.z },
	};
	b3DistanceInput input = { 0 };
	input.proxyA = (b3ShapeProxy){ corners, 8, 0.0f };
	input.proxyB = *proxy;
	input.transform = b3Transform_identity;
	input.useRadii = true;
	b3SimplexCache cache = { 0 };
	b3DistanceOutput out = b3ShapeDistance( &input, &cache, NULL, 0 );
	if ( out.distance <= B3_OVERLAP_SLOP )
	{
		if ( outPoint != NULL )
		{
			*outPoint = out.pointA;
		}
		return true;
	}
	return false;
}

static bool b3OverlapVoxelAt( const b3VoxelData* data, b3Transform shapeTransform, const b3ShapeProxy* proxy,
							  int outCell[3], b3Vec3* outPoint )
{
	if ( data == NULL || data->solidCellCount <= 0 || proxy == NULL || proxy->count <= 0 )
	{
		return false;
	}

	b3Vec3 localPoints[B3_MAX_SHAPE_CAST_POINTS];
	b3ShapeProxy localProxy = b3MakeLocalProxy( proxy, shapeTransform, localPoints );
	b3AABB bounds = b3ComputeProxyAABB( &localProxy );

	float h = data->cellSize;
	b3AABB gridBox = {
		data->origin,
		{
			data->origin.x + (float)data->cellCountX * h,
			data->origin.y + (float)data->cellCountY * h,
			data->origin.z + (float)data->cellCountZ * h,
		},
	};
	if ( !b3AABB_Overlaps( bounds, gridBox ) )
	{
		return false;
	}

	// O(1) solid interior centroid containment check.
	b3Vec3 centroid = b3Vec3_zero;
	for ( int i = 0; i < localProxy.count; ++i )
	{
		centroid = b3Add( centroid, localProxy.points[i] );
	}
	centroid = b3MulSV( 1.0f / (float)localProxy.count, centroid );

	float invH = data->invCellSize;
	int cx = (int)floorf( ( centroid.x - data->origin.x ) * invH );
	int cy = (int)floorf( ( centroid.y - data->origin.y ) * invH );
	int cz = (int)floorf( ( centroid.z - data->origin.z ) * invH );
	if ( b3VoxelGetCellInterior( data, cx, cy, cz ) )
	{
		if ( outCell != NULL )
		{
			outCell[0] = cx;
			outCell[1] = cy;
			outCell[2] = cz;
		}
		if ( outPoint != NULL )
		{
			*outPoint = centroid;
		}
		return true;
	}

	int ix0 = b3MaxInt( 0, (int)floorf( ( bounds.lowerBound.x - data->origin.x ) * invH ) );
	int iy0 = b3MaxInt( 0, (int)floorf( ( bounds.lowerBound.y - data->origin.y ) * invH ) );
	int iz0 = b3MaxInt( 0, (int)floorf( ( bounds.lowerBound.z - data->origin.z ) * invH ) );
	int ix1 = b3MinInt( data->cellCountX - 1, (int)floorf( ( bounds.upperBound.x - data->origin.x ) * invH ) );
	int iy1 = b3MinInt( data->cellCountY - 1, (int)floorf( ( bounds.upperBound.y - data->origin.y ) * invH ) );
	int iz1 = b3MinInt( data->cellCountZ - 1, (int)floorf( ( bounds.upperBound.z - data->origin.z ) * invH ) );
	if ( ix0 > ix1 || iy0 > iy1 || iz0 > iz1 )
	{
		return false;
	}

	for ( int bz = iz0 >> 3; bz <= iz1 >> 3; ++bz )
	{
		int oz = bz << 3;
		int lz0 = b3MaxInt( 0, iz0 - oz );
		int lz1 = b3MinInt( 7, iz1 - oz );
		for ( int by = iy0 >> 3; by <= iy1 >> 3; ++by )
		{
			int oy = by << 3;
			int ly0 = b3MaxInt( 0, iy0 - oy );
			int ly1 = b3MinInt( 7, iy1 - oy );
			for ( int bx = ix0 >> 3; bx <= ix1 >> 3; ++bx )
			{
				if ( !b3VoxelBitTest( data->solidBricks, b3VoxelBrickBitIndex( data, bx, by, bz ) ) )
				{
					continue;
				}
				int ox = bx << 3;
				int lx0 = b3MaxInt( 0, ix0 - ox );
				int lx1 = b3MinInt( 7, ix1 - ox );
				uint16_t bIdx = data->directory[b3VoxelDirIndex( data, bx, by, bz )];
				bool fullInterior = ( ox + 8 <= data->cellCountX ) && ( oy + 8 <= data->cellCountY ) &&
									( oz + 8 <= data->cellCountZ );

				if ( bIdx == B3_VOXEL_BRICK_FULL && fullInterior )
				{
					b3AABB brickBox = {
						{ data->origin.x + (float)ox * h, data->origin.y + (float)oy * h, data->origin.z + (float)oz * h },
						{ data->origin.x + (float)( ox + 8 ) * h, data->origin.y + (float)( oy + 8 ) * h,
						  data->origin.z + (float)( oz + 8 ) * h },
					};
					b3Vec3 hitPt = b3Vec3_zero;
					if ( b3VoxProxyOverlapsBoxAt( &localProxy, brickBox, &hitPt ) )
					{
						if ( outCell != NULL )
						{
							outCell[0] = b3ClampInt( (int)floorf( ( hitPt.x - data->origin.x ) * invH ), ox, ox + 7 );
							outCell[1] = b3ClampInt( (int)floorf( ( hitPt.y - data->origin.y ) * invH ), oy, oy + 7 );
							outCell[2] = b3ClampInt( (int)floorf( ( hitPt.z - data->origin.z ) * invH ), oz, oz + 7 );
						}
						if ( outPoint != NULL )
						{
							*outPoint = hitPt;
						}
						return true;
					}
					continue;
				}

				const b3VoxelBrick* b = data->bricks + bIdx;
				uint64_t xMask = ( ( 1ULL << ( lx1 - lx0 + 1 ) ) - 1ULL ) << lx0;
				uint64_t winMask = 0ULL;
				for ( int ly = ly0; ly <= ly1; ++ly )
				{
					winMask |= xMask << ( ly << 3 );
				}

				for ( int lz = lz0; lz <= lz1; ++lz )
				{
					uint64_t slice = b->words[lz] & winMask & b3VoxelInteriorSliceMask( data, bx, by, bz, lz );
					while ( slice != 0ULL )
					{
						int bit = (int)b3CTZ64( slice );
						slice &= slice - 1ULL;
						int gx = ox + ( bit & 7 );
						int gy = oy + ( bit >> 3 );
						int gz = oz + lz;
						b3AABB cellBox = {
							{ data->origin.x + (float)gx * h, data->origin.y + (float)gy * h, data->origin.z + (float)gz * h },
							{ data->origin.x + (float)( gx + 1 ) * h, data->origin.y + (float)( gy + 1 ) * h,
							  data->origin.z + (float)( gz + 1 ) * h },
						};
						b3Vec3 hitPt = b3Vec3_zero;
						if ( b3VoxProxyOverlapsBoxAt( &localProxy, cellBox, &hitPt ) )
						{
							if ( outCell != NULL )
							{
								outCell[0] = gx;
								outCell[1] = gy;
								outCell[2] = gz;
							}
							if ( outPoint != NULL )
							{
								*outPoint = hitPt;
							}
							return true;
						}
					}
				}
			}
		}
	}

	return false;
}

bool b3OverlapVoxel( const b3VoxelData* data, b3Transform shapeTransform, const b3ShapeProxy* proxy )
{
	return b3OverlapVoxelAt( data, shapeTransform, proxy, NULL, NULL );
}

static bool b3VoxCastProxyAtBox( const b3ShapeProxy* proxy, b3Vec3 translation, float maxFraction, bool canEncroach,
								 b3AABB box, b3CastOutput* out )
{
	if ( proxy->count == 1 )
	{
		// Exact sphere-vs-AABB cast via Minkowski slab test (corner rounding via b3ShapeCast when near corners).
		float r = proxy->radius;
		b3AABB expanded = {
			{ box.lowerBound.x - r, box.lowerBound.y - r, box.lowerBound.z - r },
			{ box.upperBound.x + r, box.upperBound.y + r, box.upperBound.z + r },
		};
		float tMin = 0.0f;
		int face = 0;
		if ( !b3VoxSlabSegmentHit( expanded, proxy->points[0], translation, maxFraction, &tMin, &face ) )
		{
			return false;
		}
		b3Vec3 cAtT = b3MulAdd( proxy->points[0], tMin, translation );
		b3Vec3 closest = b3VoxelClosestPointOnAABB( box, cAtT );
		float dist = b3Distance( cAtT, closest );
		if ( dist <= r + 1.0e-5f )
		{
			out->hit = true;
			out->fraction = tMin;
			out->point = closest;
			out->normal = face < 6 ? b3_voxelFaceNormals[face] : b3Vec3_zero;
			out->iterations = 1;
			return true;
		}
	}

	b3Vec3 lo = box.lowerBound;
	b3Vec3 hi = box.upperBound;
	b3Vec3 corners[8] = {
		{ lo.x, lo.y, lo.z }, { hi.x, lo.y, lo.z }, { lo.x, hi.y, lo.z }, { hi.x, hi.y, lo.z },
		{ lo.x, lo.y, hi.z }, { hi.x, lo.y, hi.z }, { lo.x, hi.y, hi.z }, { hi.x, hi.y, hi.z },
	};
	b3ShapeCastPairInput pair = { 0 };
	pair.proxyA = (b3ShapeProxy){ corners, 8, 0.0f };
	pair.proxyB = *proxy;
	pair.transform = b3Transform_identity;
	pair.translationB = translation;
	pair.maxFraction = maxFraction;
	pair.canEncroach = canEncroach;
	b3CastOutput cast = b3ShapeCast( &pair );
	if ( cast.hit && cast.fraction < maxFraction )
	{
		*out = cast;
		return true;
	}
	return false;
}

static bool b3VoxCastProxyAtFaceRect( const b3ShapeProxy* proxy, b3Vec3 translation, float maxFraction,
									  bool canEncroach, int wAxis, int uAxis, int vAxis, float wPlane, float uMin,
									  float uMax, float vMin, float vMax, b3CastOutput* out )
{
	if ( proxy->count == 1 )
	{
		b3AABB rect = { b3Vec3_zero, b3Vec3_zero };
		if ( wAxis == 0 ) { rect.lowerBound.x = wPlane; rect.upperBound.x = wPlane; }
		else if ( wAxis == 1 ) { rect.lowerBound.y = wPlane; rect.upperBound.y = wPlane; }
		else { rect.lowerBound.z = wPlane; rect.upperBound.z = wPlane; }
		if ( uAxis == 0 ) { rect.lowerBound.x = uMin; rect.upperBound.x = uMax; }
		else if ( uAxis == 1 ) { rect.lowerBound.y = uMin; rect.upperBound.y = uMax; }
		else { rect.lowerBound.z = uMin; rect.upperBound.z = uMax; }
		if ( vAxis == 0 ) { rect.lowerBound.x = vMin; rect.upperBound.x = vMax; }
		else if ( vAxis == 1 ) { rect.lowerBound.y = vMin; rect.upperBound.y = vMax; }
		else { rect.lowerBound.z = vMin; rect.upperBound.z = vMax; }
		return b3VoxCastProxyAtBox( proxy, translation, maxFraction, canEncroach, rect, out );
	}

	b3Vec3 corners[4] = { b3Vec3_zero, b3Vec3_zero, b3Vec3_zero, b3Vec3_zero };
	for ( int i = 0; i < 4; ++i )
	{
		float u = ( i == 1 || i == 2 ) ? uMax : uMin;
		float v = ( i == 2 || i == 3 ) ? vMax : vMin;
		if ( wAxis == 0 ) corners[i].x = wPlane;
		else if ( wAxis == 1 ) corners[i].y = wPlane;
		else corners[i].z = wPlane;
		if ( uAxis == 0 ) corners[i].x = u;
		else if ( uAxis == 1 ) corners[i].y = u;
		else corners[i].z = u;
		if ( vAxis == 0 ) corners[i].x = v;
		else if ( vAxis == 1 ) corners[i].y = v;
		else corners[i].z = v;
	}
	b3ShapeCastPairInput pair = { 0 };
	pair.proxyA = (b3ShapeProxy){ corners, 4, 0.0f };
	pair.proxyB = *proxy;
	pair.transform = b3Transform_identity;
	pair.translationB = translation;
	pair.maxFraction = maxFraction;
	pair.canEncroach = canEncroach;
	b3CastOutput cast = b3ShapeCast( &pair );
	if ( cast.hit && cast.fraction < maxFraction )
	{
		*out = cast;
		return true;
	}
	return false;
}

b3CastOutput b3ShapeCastVoxel( const b3VoxelData* data, const b3ShapeCastInput* input )
{
	b3CastOutput best = { 0 };
	best.materialIndex = -1;
	if ( data == NULL || data->solidCellCount <= 0 || input == NULL || input->proxy.count <= 0 )
	{
		return best;
	}

	// Exact t = 0 initial overlap check (including solid interior and endpoint witness).
	int hitCell[3] = { 0, 0, 0 };
	b3Vec3 hitPoint = b3Vec3_zero;
	if ( b3OverlapVoxelAt( data, b3Transform_identity, &input->proxy, hitCell, &hitPoint ) )
	{
		best.hit = true;
		best.fraction = 0.0f;
		best.point = hitPoint;
		float dLenSq = b3Dot( input->translation, input->translation );
		best.normal = dLenSq > 1.0e-12f ? b3MulSV( -1.0f / sqrtf( dLenSq ), input->translation ) : b3Vec3_zero;
		best.triangleIndex = b3PackVoxelHit( data, hitCell[0], hitCell[1], hitCell[2], b3_voxelFaceCornerOrInterior );
		best.materialIndex = (int)b3VoxelGetBrickMaterial( data, b3VoxelDirIndex( data, hitCell[0] >> 3, hitCell[1] >> 3, hitCell[2] >> 3 ) );
		return best;
	}

	b3AABB startBounds = b3ComputeProxyAABB( &input->proxy );
	b3Vec3 pCenter = b3AABB_Center( startBounds );
	b3Vec3 pExtents = b3AABB_Extents( startBounds );
	float maxFraction = input->maxFraction;
	if ( maxFraction <= 0.0f )
	{
		return best;
	}

	b3AABB sweptBounds = {
		b3Min( startBounds.lowerBound, b3Add( startBounds.lowerBound, b3MulSV( maxFraction, input->translation ) ) ),
		b3Max( startBounds.upperBound, b3Add( startBounds.upperBound, b3MulSV( maxFraction, input->translation ) ) ),
	};
	if ( !b3AABB_Overlaps( sweptBounds, data->tightLocalAABB ) )
	{
		return best;
	}

	float h = data->cellSize;
	float invH = data->invCellSize;
	uint8_t oppMask = 0u;
	if ( input->translation.x < 0.0f ) oppMask |= B3_VOXEL_MASK_POS_X;
	if ( input->translation.x > 0.0f ) oppMask |= B3_VOXEL_MASK_NEG_X;
	if ( input->translation.y < 0.0f ) oppMask |= B3_VOXEL_MASK_POS_Y;
	if ( input->translation.y > 0.0f ) oppMask |= B3_VOXEL_MASK_NEG_Y;
	if ( input->translation.z < 0.0f ) oppMask |= B3_VOXEL_MASK_POS_Z;
	if ( input->translation.z > 0.0f ) oppMask |= B3_VOXEL_MASK_NEG_Z;
	if ( oppMask == 0u )
	{
		return best;
	}

	int lo[3] = {
		b3MaxInt( 0, (int)floorf( ( sweptBounds.lowerBound.x - data->origin.x ) * invH ) ),
		b3MaxInt( 0, (int)floorf( ( sweptBounds.lowerBound.y - data->origin.y ) * invH ) ),
		b3MaxInt( 0, (int)floorf( ( sweptBounds.lowerBound.z - data->origin.z ) * invH ) ),
	};
	int hi[3] = {
		b3MinInt( data->cellCountX - 1, (int)floorf( ( sweptBounds.upperBound.x - data->origin.x ) * invH ) ),
		b3MinInt( data->cellCountY - 1, (int)floorf( ( sweptBounds.upperBound.y - data->origin.y ) * invH ) ),
		b3MinInt( data->cellCountZ - 1, (int)floorf( ( sweptBounds.upperBound.z - data->origin.z ) * invH ) ),
	};
	if ( lo[0] > hi[0] || lo[1] > hi[1] || lo[2] > hi[2] )
	{
		return best;
	}

	uint64_t activeSlices[6];
	if ( !b3VoxelActiveFaceSlices( data, lo, hi, activeSlices ) )
	{
		// Check whether the swept region lies completely inside a BRICK_FULL interior brick.
		int bx0 = lo[0] >> 3, by0 = lo[1] >> 3, bz0 = lo[2] >> 3;
		int bx1 = hi[0] >> 3, by1 = hi[1] >> 3, bz1 = hi[2] >> 3;
		for ( int bz = bz0; bz <= bz1; ++bz )
		{
			for ( int by = by0; by <= by1; ++by )
			{
				for ( int bx = bx0; bx <= bx1; ++bx )
				{
					int dIdx = b3VoxelDirIndex( data, bx, by, bz );
					if ( data->directory[dIdx] == B3_VOXEL_BRICK_FULL )
					{
						int ox = bx << 3, oy = by << 3, oz = bz << 3;
						b3AABB brickBox = {
							{ data->origin.x + (float)ox * h, data->origin.y + (float)oy * h, data->origin.z + (float)oz * h },
							{ data->origin.x + (float)b3MinInt( ox + 8, data->cellCountX ) * h,
							  data->origin.y + (float)b3MinInt( oy + 8, data->cellCountY ) * h,
							  data->origin.z + (float)b3MinInt( oz + 8, data->cellCountZ ) * h },
						};
						b3CastOutput cand = { 0 };
						if ( b3VoxCastProxyAtBox( &input->proxy, input->translation, maxFraction, input->canEncroach, brickBox, &cand ) )
						{
							maxFraction = cand.fraction;
							best = cand;
							int hx = b3ClampInt( (int)floorf( ( cand.point.x - data->origin.x ) * invH ), ox, b3MinInt( ox + 7, data->cellCountX - 1 ) );
							int hy = b3ClampInt( (int)floorf( ( cand.point.y - data->origin.y ) * invH ), oy, b3MinInt( oy + 7, data->cellCountY - 1 ) );
							int hz = b3ClampInt( (int)floorf( ( cand.point.z - data->origin.z ) * invH ), oz, b3MinInt( oz + 7, data->cellCountZ - 1 ) );
							int hitFace = cand.fraction > 0.0f ? b3VoxelFaceCodeFromNormal( cand.normal ) : b3_voxelFaceCornerOrInterior;
							best.triangleIndex = b3PackVoxelHit( data, hx, hy, hz, hitFace );
							best.materialIndex = (int)b3VoxelGetBrickMaterial( data, dIdx );
						}
					}
				}
			}
		}
		return best;
	}

	// Test coalesced 1-cell-thick exposed face slabs front-to-back along each opposing direction.
	for ( int d = 0; d < 6; ++d )
	{
		if ( ( oppMask & ( 1u << d ) ) == 0u || activeSlices[d] == 0ULL )
		{
			continue;
		}
		int wAxis = d >> 1;
		int wSign = ( ( d & 1 ) == 0 ) ? 1 : -1;
		int uAxis = ( wAxis == 0 ) ? 1 : 0;
		int vAxis = ( wAxis == 2 ) ? 1 : 2;
		int w0 = lo[wAxis], w1 = hi[wAxis];
		int u0All = lo[uAxis], u1All = hi[uAxis];
		int v0All = lo[vAxis], v1All = hi[vAxis];
		float origW = wAxis == 0 ? data->origin.x : ( wAxis == 1 ? data->origin.y : data->origin.z );
		float origU = uAxis == 0 ? data->origin.x : ( uAxis == 1 ? data->origin.y : data->origin.z );
		float origV = vAxis == 0 ? data->origin.x : ( vAxis == 1 ? data->origin.y : data->origin.z );
		bool useBits = ( w1 - w0 ) < 64;
		uint64_t wBits = activeSlices[d];

		// Iterate front-to-back: for wSign > 0 (+face, motion < 0), scan high->low w.
		int wStart = ( wSign > 0 ) ? w1 : w0;
		int wEnd = ( wSign > 0 ) ? ( w0 - 1 ) : ( w1 + 1 );
		int wStep = ( wSign > 0 ) ? -1 : 1;

		for ( int w = wStart; w != wEnd; w += wStep )
		{
			if ( useBits )
			{
				if ( wBits == 0ULL )
				{
					break;
				}
				if ( wSign > 0 )
				{
					uint32_t hi = (uint32_t)( wBits >> 32 );
					int clz = hi != 0u ? (int)b3CLZ32( hi ) : ( 32 + (int)b3CLZ32( (uint32_t)wBits ) );
					int bit = 63 - clz;
					wBits &= ~( 1ULL << bit );
					w = w0 + bit;
					if ( w < w0 ) break;
				}
				else
				{
					int bit = (int)b3CTZ64( wBits );
					wBits &= wBits - 1ULL;
					w = w0 + bit;
					if ( w > w1 ) break;
				}
			}

			float wPlane = origW + (float)( w + ( wSign > 0 ? 1 : 0 ) ) * h;
			float pMaxW = ( wSign > 0 ) ? ( wAxis == 0 ? startBounds.upperBound.x
													   : ( wAxis == 1 ? startBounds.upperBound.y : startBounds.upperBound.z ) )
										: -( wAxis == 0 ? startBounds.lowerBound.x
														: ( wAxis == 1 ? startBounds.lowerBound.y : startBounds.lowerBound.z ) );
			if ( pMaxW < (float)wSign * wPlane - 1.0e-5f )
			{
				continue;
			}
			for ( int vTile = v0All; vTile <= v1All; vTile += 32 )
			{
				int vEndTile = b3MinInt( v1All, vTile + 31 );
				int vLen = vEndTile - vTile + 1;
				for ( int uTile = u0All; uTile <= u1All; uTile += 32 )
				{
					int uEndTile = b3MinInt( u1All, uTile + 31 );
					int uLen = uEndTile - uTile + 1;
					uint32_t mask[32];
					if ( !b3VoxelFillFaceTileMask( data, wAxis, wSign, uAxis, vAxis, w, uTile, uLen, vTile, vLen, mask ) )
					{
						continue;
					}

					for ( int dv = 0; dv < vLen; ++dv )
					{
						while ( mask[dv] != 0u )
						{
							int du0 = (int)b3CTZ32( mask[dv] );
							uint32_t shifted = mask[dv] >> du0;
							int runLen = ( shifted == 0xFFFFFFFFu ) ? ( 32 - du0 ) : (int)b3CTZ32( ~shifted );
							uint32_t runMask = ( runLen == 32 ) ? 0xFFFFFFFFu : ( ( ( 1u << runLen ) - 1u ) << du0 );
							int dv1 = dv + 1;
							while ( dv1 < vLen && ( mask[dv1] & runMask ) == runMask )
							{
								mask[dv1] &= ~runMask;
								++dv1;
							}
							mask[dv] &= ~runMask;

							float uMin = origU + (float)( uTile + du0 ) * h;
							float uMax = origU + (float)( uTile + du0 + runLen ) * h;
							float vMin = origV + (float)( vTile + dv ) * h;
							float vMax = origV + (float)( vTile + dv1 ) * h;

							b3AABB rect = { b3Vec3_zero, b3Vec3_zero };
							if ( wAxis == 0 ) { rect.lowerBound.x = wPlane; rect.upperBound.x = wPlane; }
							else if ( wAxis == 1 ) { rect.lowerBound.y = wPlane; rect.upperBound.y = wPlane; }
							else { rect.lowerBound.z = wPlane; rect.upperBound.z = wPlane; }
							if ( uAxis == 0 ) { rect.lowerBound.x = uMin; rect.upperBound.x = uMax; }
							else if ( uAxis == 1 ) { rect.lowerBound.y = uMin; rect.upperBound.y = uMax; }
							else { rect.lowerBound.z = uMin; rect.upperBound.z = uMax; }
							if ( vAxis == 0 ) { rect.lowerBound.x = vMin; rect.upperBound.x = vMax; }
							else if ( vAxis == 1 ) { rect.lowerBound.y = vMin; rect.upperBound.y = vMax; }
							else { rect.lowerBound.z = vMin; rect.upperBound.z = vMax; }

							b3AABB expRect = { b3Sub( rect.lowerBound, pExtents ), b3Add( rect.upperBound, pExtents ) };
							float tSlab = 0.0f;
							int fSlab = d;
							if ( !b3VoxSlabSegmentHit( expRect, pCenter, input->translation, maxFraction, &tSlab, &fSlab ) )
							{
								continue;
							}
							if ( best.hit && tSlab >= maxFraction )
							{
								continue;
							}

							b3CastOutput cand = { 0 };
							if ( b3VoxCastProxyAtFaceRect( &input->proxy, input->translation, maxFraction,
														   input->canEncroach, wAxis, uAxis, vAxis, wPlane, uMin, uMax,
														   vMin, vMax, &cand ) )
							{
								if ( cand.fraction > 0.0f &&
									 b3Dot( cand.normal, b3_voxelFaceNormals[d] ) <= 1.0e-3f )
								{
									continue;
								}
								int hitC[3];
								hitC[wAxis] = w;
								float pu = uAxis == 0 ? cand.point.x : ( uAxis == 1 ? cand.point.y : cand.point.z );
								float pv = vAxis == 0 ? cand.point.x : ( vAxis == 1 ? cand.point.y : cand.point.z );
								hitC[uAxis] = b3ClampInt( (int)floorf( ( pu - origU ) * invH ), uTile + du0, uTile + du0 + runLen - 1 );
								hitC[vAxis] = b3ClampInt( (int)floorf( ( pv - origV ) * invH ), vTile + dv, vTile + dv1 - 1 );
								int sx = cand.normal.x > 1.0e-3f ? 1 : ( cand.normal.x < -1.0e-3f ? -1 : 0 );
								int sy = cand.normal.y > 1.0e-3f ? 1 : ( cand.normal.y < -1.0e-3f ? -1 : 0 );
								int sz = cand.normal.z > 1.0e-3f ? 1 : ( cand.normal.z < -1.0e-3f ? -1 : 0 );
								if ( cand.fraction > 0.0f && ( sx != 0 || sy != 0 || sz != 0 ) )
								{
									uint8_t fmask = b3VoxelCellExposedMaskFast( data, hitC[0], hitC[1], hitC[2] );
									if ( !b3VoxelVoronoiActive( data, hitC[0], hitC[1], hitC[2], fmask, sx, sy, sz ) )
									{
										continue;
									}
								}
								maxFraction = cand.fraction;
								best = cand;
								int hitFace = cand.fraction > 0.0f ? b3VoxelFaceCodeFromNormal( cand.normal ) : fSlab;
								int dIdx = b3VoxelDirIndex( data, hitC[0] >> 3, hitC[1] >> 3, hitC[2] >> 3 );
								best.triangleIndex = b3PackVoxelHit( data, hitC[0], hitC[1], hitC[2], hitFace );
								best.materialIndex = (int)b3VoxelGetBrickMaterial( data, dIdx );
							}
						}
					}
				}
			}
		}
	}

	return best;
}

