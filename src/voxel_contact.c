// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "voxel.h"
#include "voxel_internal.h"

#include "contact.h"
#include "ctz.h"
#include "manifold.h"
#include "physics_world.h"
#include "shape.h"
#include "simd.h"

#include "box3d/constants.h"
#include "box3d/math_functions.h"

#include <float.h>
#include <math.h>
#include <string.h>


void b3VoxPushCand( b3VoxelCandList* list, const b3VoxelCandManifold* cand )
{
	if ( cand->pointCount <= 0 )
	{
		return;
	}
	if ( list->count == list->capacity )
	{
		if ( list->capacity >= B3_VOXEL_MAX_CAND_CAP )
		{
			return;
		}
		int newCap = list->capacity * 2;
		if ( newCap > B3_VOXEL_MAX_CAND_CAP )
		{
			newCap = B3_VOXEL_MAX_CAND_CAP;
		}
		b3VoxelCandManifold* grown = (b3VoxelCandManifold*)b3Bump( list->arena, newCap * (int)sizeof( b3VoxelCandManifold ) );
		memcpy( grown, list->items, (size_t)list->count * sizeof( b3VoxelCandManifold ) );
		list->items = grown;
		list->capacity = newCap;
	}
	list->items[list->count++] = *cand;
}

static inline float b3VoxVecAxis( b3Vec3 v, int axis )
{
	return axis == 0 ? v.x : ( axis == 1 ? v.y : v.z );
}

static inline void b3VoxSetVecAxis( b3Vec3* v, int axis, float val )
{
	if ( axis == 0 ) v->x = val;
	else if ( axis == 1 ) v->y = val;
	else v->z = val;
}

uint32_t b3VoxMakeFeatureId( int faceCode, int sliceIndex, b3FeaturePair pair )
{
	uint32_t planeKey16 = ( ( (uint32_t)faceCode & 7u ) << 13 ) | ( (uint32_t)sliceIndex & 0x1FFFu );
	uint32_t hullFeat16 = ( (uint32_t)pair.index1 << 8 ) | (uint32_t)pair.index2;
	return ( planeKey16 << 16 ) | hullFeat16;
}

static int b3VoxClipPolySlab( b3VoxelClipVtx* out, const b3VoxelClipVtx* in, int count, int axis, float sign, float bound,
							  int edgeTag )
{
	if ( count <= 0 )
	{
		return 0;
	}
	int outCount = 0;
	b3VoxelClipVtx a = in[count - 1];
	float da = ( b3VoxVecAxis( a.pos, axis ) - bound ) * sign;

	for ( int i = 0; i < count; ++i )
	{
		b3VoxelClipVtx b = in[i];
		float db = ( b3VoxVecAxis( b.pos, axis ) - bound ) * sign;

		bool aIn = ( da >= 0.0f );
		bool bIn = ( db >= 0.0f );

		if ( aIn && bIn )
		{
			if ( outCount < B3_MAX_CLIP_POINTS )
			{
				out[outCount++] = b;
			}
		}
		else if ( aIn && !bIn )
		{
			float denom = da - db;
			float t = denom > 1.0e-12f ? ( da / denom ) : 0.0f;
			if ( outCount < B3_MAX_CLIP_POINTS )
			{
				out[outCount].pos = b3Lerp( a.pos, b.pos, t );
				out[outCount].pair = b3MakeFeaturePair( b3_featureShapeA, edgeTag, b.pair.owner2, b.pair.index2 );
				outCount++;
			}
		}
		else if ( !aIn && bIn )
		{
			float denom = db - da;
			float t = denom > 1.0e-12f ? ( -da / denom ) : 0.0f;
			if ( outCount < B3_MAX_CLIP_POINTS )
			{
				out[outCount].pos = b3Lerp( a.pos, b.pos, t );
				out[outCount].pair = b3MakeFeaturePair( a.pair.owner1, a.pair.index1, b3_featureShapeA, edgeTag );
				outCount++;
			}
			if ( outCount < B3_MAX_CLIP_POINTS )
			{
				out[outCount++] = b;
			}
		}

		a = b;
		da = db;
	}

	return outCount;
}

static int b3VoxClipPolyPlane( b3VoxelClipVtx* out, const b3VoxelClipVtx* in, int count, b3Plane plane, int edgeTag )
{
	if ( count <= 0 )
	{
		return 0;
	}
	int outCount = 0;
	b3VoxelClipVtx a = in[count - 1];
	float da = b3PlaneSeparation( plane, a.pos );

	for ( int i = 0; i < count; ++i )
	{
		b3VoxelClipVtx b = in[i];
		float db = b3PlaneSeparation( plane, b.pos );
		bool aIn = ( da <= 0.0f );
		bool bIn = ( db <= 0.0f );

		if ( aIn && bIn )
		{
			if ( outCount < B3_MAX_CLIP_POINTS )
			{
				out[outCount++] = b;
			}
		}
		else if ( aIn && !bIn )
		{
			float denom = da - db;
			float t = denom < -1.0e-12f ? ( da / denom ) : 0.0f;
			if ( outCount < B3_MAX_CLIP_POINTS )
			{
				out[outCount].pos = b3Lerp( a.pos, b.pos, t );
				out[outCount].pair = b3MakeFeaturePair( b3_featureShapeB, edgeTag, b.pair.owner2, b.pair.index2 );
				outCount++;
			}
		}
		else if ( !aIn && bIn )
		{
			float denom = db - da;
			float t = denom > 1.0e-12f ? ( -da / denom ) : 0.0f;
			if ( outCount < B3_MAX_CLIP_POINTS )
			{
				out[outCount].pos = b3Lerp( a.pos, b.pos, t );
				out[outCount].pair = b3MakeFeaturePair( a.pair.owner1, a.pair.index1, b3_featureShapeB, edgeTag );
				outCount++;
			}
			if ( outCount < B3_MAX_CLIP_POINTS )
			{
				out[outCount++] = b;
			}
		}

		a = b;
		da = db;
	}

	return outCount;
}

static bool b3VoxClosestEdgePair( b3Vec3 p1, b3Vec3 q1, b3Vec3 p2, b3Vec3 q2, b3Vec3* outA, b3Vec3* outB )
{
	b3Vec3 d1 = b3Sub( q1, p1 );
	b3Vec3 d2 = b3Sub( q2, p2 );
	b3Vec3 r = b3Sub( p1, p2 );
	float a = b3Dot( d1, d1 );
	float e = b3Dot( d2, d2 );
	float f = b3Dot( d2, r );
	float s = 0.0f;
	float t = 0.0f;

	if ( a <= 1.0e-12f || e <= 1.0e-12f )
	{
		return false;
	}
	float c = b3Dot( d1, r );
	float b = b3Dot( d1, d2 );
	float denom = a * e - b * b;
	if ( denom <= 1.0e-12f * a * e )
	{
		return false;
	}

	s = b3ClampFloat( ( b * f - c * e ) / denom, 0.0f, 1.0f );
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

	*outA = b3MulAdd( p1, s, d1 );
	*outB = b3MulAdd( p2, t, d2 );
	return true;
}

// Gather candidate sphere-vs-voxel manifolds (cell AABBs + neighbor-masked Voronoi suppression).
void b3GatherVoxelSphereCandidates( b3VoxelCandList* out, const b3VoxelData* data, const b3Sphere* sphereB,
										   b3Transform xfBtoA, float specDist )
{
	b3Vec3 center = b3TransformPoint( xfBtoA, sphereB->center );
	float radius = sphereB->radius;
	float maxDist = radius + specDist;
	float maxDistSq = maxDist * maxDist;

	float h = data->cellSize;
	float invH = data->invCellSize;
	int ix0 = b3MaxInt( 0, (int)floorf( ( center.x - maxDist - data->origin.x ) * invH ) );
	int iy0 = b3MaxInt( 0, (int)floorf( ( center.y - maxDist - data->origin.y ) * invH ) );
	int iz0 = b3MaxInt( 0, (int)floorf( ( center.z - maxDist - data->origin.z ) * invH ) );
	int ix1 = b3MinInt( data->cellCountX - 1, (int)floorf( ( center.x + maxDist - data->origin.x ) * invH ) );
	int iy1 = b3MinInt( data->cellCountY - 1, (int)floorf( ( center.y + maxDist - data->origin.y ) * invH ) );
	int iz1 = b3MinInt( data->cellCountZ - 1, (int)floorf( ( center.z + maxDist - data->origin.z ) * invH ) );
	if ( ix0 > ix1 || iy0 > iy1 || iz0 > iz1 )
	{
		return;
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
				if ( !b3VoxelBitTest( data->surfaceBricks, b3VoxelBrickBitIndex( data, bx, by, bz ) ) )
				{
					continue;
				}
				int ox = bx << 3;
				int lx0 = b3MaxInt( 0, ix0 - ox );
				int lx1 = b3MinInt( 7, ix1 - ox );
				int dIdx = b3VoxelDirIndex( data, bx, by, bz );
				const b3VoxelBrick* cur = data->bricks + data->directory[dIdx];
				const b3VoxelBrick* px = data->bricks + data->directory[dIdx + 1];
				const b3VoxelBrick* nx = data->bricks + data->directory[dIdx - 1];
				const b3VoxelBrick* py = data->bricks + data->directory[dIdx + data->dirStrideY];
				const b3VoxelBrick* ny = data->bricks + data->directory[dIdx - data->dirStrideY];
				const b3VoxelBrick* pz = data->bricks + data->directory[dIdx + data->dirStrideZ];
				const b3VoxelBrick* nz = data->bricks + data->directory[dIdx - data->dirStrideZ];
				bool fullInterior = ( ox + 8 <= data->cellCountX ) && ( oy + 8 <= data->cellCountY ) &&
									( oz + 8 <= data->cellCountZ );

				uint64_t xMask = ( ( 1ULL << ( lx1 - lx0 + 1 ) ) - 1ULL ) << lx0;
				uint64_t winMask = 0ULL;
				for ( int ly = ly0; ly <= ly1; ++ly )
				{
					winMask |= xMask << ( ly << 3 );
				}

				for ( int lz = lz0; lz <= lz1; ++lz )
				{
					uint64_t im = fullInterior ? ~0ULL : b3VoxelInteriorSliceMask( data, bx, by, bz, lz );
					uint64_t faces[6];
					b3VoxelSliceExposedMasks( cur, px, nx, py, ny, pz, nz, lz, im, faces );
					uint64_t surf = ( faces[0] | faces[1] | faces[2] | faces[3] | faces[4] | faces[5] ) & winMask;
					while ( surf != 0ULL )
					{
						int bit = (int)b3CTZ64( surf );
						surf &= surf - 1ULL;
						int gx = ox + ( bit & 7 );
						int gy = oy + ( bit >> 3 );
						int gz = oz + lz;
						b3AABB box = {
							{ data->origin.x + (float)gx * h, data->origin.y + (float)gy * h, data->origin.z + (float)gz * h },
							{ data->origin.x + (float)( gx + 1 ) * h, data->origin.y + (float)( gy + 1 ) * h,
							  data->origin.z + (float)( gz + 1 ) * h },
						};
						b3Vec3 q = b3VoxelClosestPointOnAABB( box, center );
						b3Vec3 delta = b3Sub( center, q );
						float d2 = b3Dot( delta, delta );
						if ( d2 > maxDistSq || d2 <= 1.0e-12f )
						{
							continue;
						}

						int sx = delta.x > 1.0e-6f ? 1 : ( delta.x < -1.0e-6f ? -1 : 0 );
						int sy = delta.y > 1.0e-6f ? 1 : ( delta.y < -1.0e-6f ? -1 : 0 );
						int sz = delta.z > 1.0e-6f ? 1 : ( delta.z < -1.0e-6f ? -1 : 0 );
						int activeAxes = ( sx != 0 ) + ( sy != 0 ) + ( sz != 0 );
						if ( activeAxes != 1 )
						{
							uint64_t bm = 1ULL << bit;
							uint8_t fmask = ( ( faces[0] & bm ) ? B3_VOXEL_MASK_POS_X : 0u ) |
											( ( faces[1] & bm ) ? B3_VOXEL_MASK_NEG_X : 0u ) |
											( ( faces[2] & bm ) ? B3_VOXEL_MASK_POS_Y : 0u ) |
											( ( faces[3] & bm ) ? B3_VOXEL_MASK_NEG_Y : 0u ) |
											( ( faces[4] & bm ) ? B3_VOXEL_MASK_POS_Z : 0u ) |
											( ( faces[5] & bm ) ? B3_VOXEL_MASK_NEG_Z : 0u );
							if ( !b3VoxelVoronoiActive( data, gx, gy, gz, fmask, sx, sy, sz ) )
							{
								continue;
							}
						}
						else
						{
							uint64_t bm = 1ULL << bit;
							if ( ( sx > 0 && !( faces[0] & bm ) ) || ( sx < 0 && !( faces[1] & bm ) ) ||
								 ( sy > 0 && !( faces[2] & bm ) ) || ( sy < 0 && !( faces[3] & bm ) ) ||
								 ( sz > 0 && !( faces[4] & bm ) ) || ( sz < 0 && !( faces[5] & bm ) ) )
							{
								continue;
							}
						}

						float dist = sqrtf( d2 );
						b3Vec3 normal = b3MulSV( 1.0f / dist, delta );
						float sep = dist - radius;
						int faceCode = b3_voxelFaceConvexEdge;
						int sliceIdx = 0;
						if ( activeAxes == 1 )
						{
							if ( sx != 0 ) { faceCode = sx > 0 ? b3_voxelFacePosX : b3_voxelFaceNegX; sliceIdx = gx; }
							else if ( sy != 0 ) { faceCode = sy > 0 ? b3_voxelFacePosY : b3_voxelFaceNegY; sliceIdx = gy; }
							else { faceCode = sz > 0 ? b3_voxelFacePosZ : b3_voxelFaceNegZ; sliceIdx = gz; }
						}
						else if ( activeAxes == 3 )
						{
							faceCode = b3_voxelFaceCornerOrInterior;
							sliceIdx = ( gx + gy + gz ) & 0x1FFF;
						}
						else
						{
							sliceIdx = ( ( sx != 0 ? gx : gy ) ^ ( sz != 0 ? gz : gy ) ) & 0x1FFF;
						}

						b3VoxelCandManifold cand = { 0 };
						cand.normal = normal;
						cand.pointCount = 1;
						cand.points[0].point = b3MulAdd( q, 0.5f * sep, normal );
						cand.points[0].separation = sep;
						cand.points[0].pair = b3FeaturePair_single;
						cand.points[0].triangleIndex = b3PackVoxelHit( data, gx, gy, gz, faceCode );
						cand.planeNormal = normal;
						cand.planeOffset = b3Dot( normal, q );
						cand.sliceIndex = sliceIdx;
						cand.faceCode = (uint8_t)faceCode;
						b3VoxPushCand( out, &cand );
					}
				}
			}
		}
	}
}

// Gather candidate capsule-vs-voxel manifolds (including flat 2-point horizontal floor contact).
void b3GatherVoxelCapsuleCandidates( b3VoxelCandList* out, const b3VoxelData* data, const b3Capsule* capB,
											b3Transform xfBtoA, float specDist )
{
	b3Vec3 c1 = b3TransformPoint( xfBtoA, capB->center1 );
	b3Vec3 c2 = b3TransformPoint( xfBtoA, capB->center2 );
	float radius = capB->radius;
	float maxDist = radius + specDist;
	b3Vec3 rVec = { maxDist, maxDist, maxDist };
	b3AABB bounds = { b3Sub( b3Min( c1, c2 ), rVec ), b3Add( b3Max( c1, c2 ), rVec ) };

	b3Vec3 segVec = b3Sub( c2, c1 );
	float segLen = b3Length( segVec );
	b3Vec3 segDir = segLen > 1.0e-6f ? b3MulSV( 1.0f / segLen, segVec ) : (b3Vec3){ 0.0f, 1.0f, 0.0f };

	float h = data->cellSize;
	float invH = data->invCellSize;
	int ix0 = b3MaxInt( 0, (int)floorf( ( bounds.lowerBound.x - data->origin.x ) * invH ) );
	int iy0 = b3MaxInt( 0, (int)floorf( ( bounds.lowerBound.y - data->origin.y ) * invH ) );
	int iz0 = b3MaxInt( 0, (int)floorf( ( bounds.lowerBound.z - data->origin.z ) * invH ) );
	int ix1 = b3MinInt( data->cellCountX - 1, (int)floorf( ( bounds.upperBound.x - data->origin.x ) * invH ) );
	int iy1 = b3MinInt( data->cellCountY - 1, (int)floorf( ( bounds.upperBound.y - data->origin.y ) * invH ) );
	int iz1 = b3MinInt( data->cellCountZ - 1, (int)floorf( ( bounds.upperBound.z - data->origin.z ) * invH ) );
	if ( ix0 > ix1 || iy0 > iy1 || iz0 > iz1 )
	{
		return;
	}

	b3Vec3 segLo = b3Min( c1, c2 );
	b3Vec3 segHi = b3Max( c1, c2 );
	float maxDistSq = maxDist * maxDist;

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
				if ( !b3VoxelBitTest( data->surfaceBricks, b3VoxelBrickBitIndex( data, bx, by, bz ) ) )
				{
					continue;
				}
				int ox = bx << 3;
				int lx0 = b3MaxInt( 0, ix0 - ox );
				int lx1 = b3MinInt( 7, ix1 - ox );
				int dIdx = b3VoxelDirIndex( data, bx, by, bz );
				const b3VoxelBrick* cur = data->bricks + data->directory[dIdx];
				const b3VoxelBrick* px = data->bricks + data->directory[dIdx + 1];
				const b3VoxelBrick* nx = data->bricks + data->directory[dIdx - 1];
				const b3VoxelBrick* py = data->bricks + data->directory[dIdx + data->dirStrideY];
				const b3VoxelBrick* ny = data->bricks + data->directory[dIdx - data->dirStrideY];
				const b3VoxelBrick* pz = data->bricks + data->directory[dIdx + data->dirStrideZ];
				const b3VoxelBrick* nz = data->bricks + data->directory[dIdx - data->dirStrideZ];
				bool fullInterior = ( ox + 8 <= data->cellCountX ) && ( oy + 8 <= data->cellCountY ) &&
									( oz + 8 <= data->cellCountZ );

				uint64_t xMask = ( ( 1ULL << ( lx1 - lx0 + 1 ) ) - 1ULL ) << lx0;
				uint64_t winMask = 0ULL;
				for ( int ly = ly0; ly <= ly1; ++ly )
				{
					winMask |= xMask << ( ly << 3 );
				}

				for ( int lz = lz0; lz <= lz1; ++lz )
				{
					uint64_t im = fullInterior ? ~0ULL : b3VoxelInteriorSliceMask( data, bx, by, bz, lz );
					uint64_t faces[6];
					b3VoxelSliceExposedMasks( cur, px, nx, py, ny, pz, nz, lz, im, faces );
					uint64_t surf = ( faces[0] | faces[1] | faces[2] | faces[3] | faces[4] | faces[5] ) & winMask;
					while ( surf != 0ULL )
					{
						int bit = (int)b3CTZ64( surf );
						surf &= surf - 1ULL;
						int gx = ox + ( bit & 7 );
						int gy = oy + ( bit >> 3 );
						int gz = oz + lz;
						b3AABB box = {
							{ data->origin.x + (float)gx * h, data->origin.y + (float)gy * h, data->origin.z + (float)gz * h },
							{ data->origin.x + (float)( gx + 1 ) * h, data->origin.y + (float)( gy + 1 ) * h,
							  data->origin.z + (float)( gz + 1 ) * h },
						};
						float dxBox = b3MaxFloat( 0.0f, b3MaxFloat( box.lowerBound.x - segHi.x, segLo.x - box.upperBound.x ) );
						float dyBox = b3MaxFloat( 0.0f, b3MaxFloat( box.lowerBound.y - segHi.y, segLo.y - box.upperBound.y ) );
						float dzBox = b3MaxFloat( 0.0f, b3MaxFloat( box.lowerBound.z - segHi.z, segLo.z - box.upperBound.z ) );
						if ( dxBox * dxBox + dyBox * dyBox + dzBox * dzBox > maxDistSq )
						{
							continue;
						}
						b3Vec3 segPt, boxPt;
						float dist = b3VoxelSegmentToAABB( c1, c2, box, &segPt, &boxPt );
						if ( dist > maxDist || dist <= 1.0e-6f )
						{
							continue;
						}

						b3Vec3 delta = b3Sub( segPt, boxPt );
						int sx = delta.x > 1.0e-6f ? 1 : ( delta.x < -1.0e-6f ? -1 : 0 );
						int sy = delta.y > 1.0e-6f ? 1 : ( delta.y < -1.0e-6f ? -1 : 0 );
						int sz = delta.z > 1.0e-6f ? 1 : ( delta.z < -1.0e-6f ? -1 : 0 );
						uint64_t bm = 1ULL << bit;
						uint8_t fmask = ( ( faces[0] & bm ) ? B3_VOXEL_MASK_POS_X : 0u ) |
										( ( faces[1] & bm ) ? B3_VOXEL_MASK_NEG_X : 0u ) |
										( ( faces[2] & bm ) ? B3_VOXEL_MASK_POS_Y : 0u ) |
										( ( faces[3] & bm ) ? B3_VOXEL_MASK_NEG_Y : 0u ) |
										( ( faces[4] & bm ) ? B3_VOXEL_MASK_POS_Z : 0u ) |
										( ( faces[5] & bm ) ? B3_VOXEL_MASK_NEG_Z : 0u );
						if ( !b3VoxelVoronoiActive( data, gx, gy, gz, fmask, sx, sy, sz ) )
						{
							continue;
						}

						b3Vec3 normal = b3MulSV( 1.0f / dist, delta );
						float sep = dist - radius;
						int activeAxes = ( sx != 0 ) + ( sy != 0 ) + ( sz != 0 );
						int faceCode = b3_voxelFaceConvexEdge;
						int sliceIdx = 0;
						int wAxis = 1;
						if ( activeAxes == 1 )
						{
							if ( sx != 0 ) { faceCode = sx > 0 ? b3_voxelFacePosX : b3_voxelFaceNegX; sliceIdx = gx; wAxis = 0; }
							else if ( sy != 0 ) { faceCode = sy > 0 ? b3_voxelFacePosY : b3_voxelFaceNegY; sliceIdx = gy; wAxis = 1; }
							else { faceCode = sz > 0 ? b3_voxelFacePosZ : b3_voxelFaceNegZ; sliceIdx = gz; wAxis = 2; }
						}
						else if ( activeAxes == 3 )
						{
							faceCode = b3_voxelFaceCornerOrInterior;
							sliceIdx = ( gx + gy + gz ) & 0x1FFF;
						}
						else
						{
							sliceIdx = ( ( sx != 0 ? gx : gy ) ^ ( sz != 0 ? gz : gy ) ) & 0x1FFF;
						}

						b3VoxelCandManifold cand = { 0 };
						cand.normal = normal;
						cand.planeNormal = normal;
						cand.planeOffset = b3Dot( normal, boxPt );
						cand.sliceIndex = sliceIdx;
						cand.faceCode = (uint8_t)faceCode;
						int packed = b3PackVoxelHit( data, gx, gy, gz, faceCode );

						// When a capsule lies nearly parallel to an exposed cardinal face, emit both
						// endpoints clipped to the face rect so it rests on a stable 2-point line.
						if ( activeAxes == 1 && segLen > 1.0e-5f && b3AbsFloat( b3Dot( segDir, normal ) ) < 0.05f )
						{
							float planeCoord = b3VoxVecAxis( boxPt, wAxis );
							int uAxis = ( wAxis == 0 ) ? 1 : 0;
							int vAxis = ( wAxis == 2 ) ? 1 : 2;
							float uMin = b3VoxVecAxis( box.lowerBound, uAxis );
							float uMax = b3VoxVecAxis( box.upperBound, uAxis );
							float vMin = b3VoxVecAxis( box.lowerBound, vAxis );
							float vMax = b3VoxVecAxis( box.upperBound, vAxis );
							b3Vec3 endPts[2] = { c1, c2 };
							float t0 = 0.0f, t1 = 1.0f;
							for ( int k = 0; k < 2; ++k )
							{
								int ax = ( k == 0 ) ? uAxis : vAxis;
								float lo = ( k == 0 ) ? uMin : vMin;
								float hi = ( k == 0 ) ? uMax : vMax;
								float o = b3VoxVecAxis( endPts[0], ax );
								float dv = b3VoxVecAxis( segVec, ax );
								if ( b3AbsFloat( dv ) < 1.0e-8f )
								{
									if ( o < lo || o > hi ) { t0 = 1.0f; t1 = 0.0f; }
								}
								else
								{
									float ta = ( lo - o ) / dv;
									float tb = ( hi - o ) / dv;
									if ( ta > tb ) { float tmp = ta; ta = tb; tb = tmp; }
									t0 = b3MaxFloat( t0, ta );
									t1 = b3MinFloat( t1, tb );
								}
							}
							if ( t0 <= t1 )
							{
								b3Vec3 s0 = b3MulAdd( c1, t0, segVec );
								b3Vec3 s1 = b3MulAdd( c1, t1, segVec );
								float d0 = b3Dot( b3Sub( s0, boxPt ), normal );
								float d1 = b3Dot( b3Sub( s1, boxPt ), normal );
								if ( d0 <= maxDist )
								{
									b3Vec3 p0 = s0;
									b3VoxSetVecAxis( &p0, wAxis, planeCoord );
									float sVal = d0 - radius;
									cand.points[cand.pointCount].point = b3MulAdd( p0, 0.5f * sVal, normal );
									cand.points[cand.pointCount].separation = sVal;
									cand.points[cand.pointCount].pair = b3MakeFeaturePair( b3_featureShapeB, 0, b3_featureShapeB, 0 );
									cand.points[cand.pointCount].triangleIndex = packed;
									cand.pointCount++;
								}
								if ( t1 - t0 > 1.0e-4f && d1 <= maxDist && cand.pointCount < B3_MAX_MANIFOLD_POINTS )
								{
									b3Vec3 p1 = s1;
									b3VoxSetVecAxis( &p1, wAxis, planeCoord );
									float sVal = d1 - radius;
									cand.points[cand.pointCount].point = b3MulAdd( p1, 0.5f * sVal, normal );
									cand.points[cand.pointCount].separation = sVal;
									cand.points[cand.pointCount].pair = b3MakeFeaturePair( b3_featureShapeB, 1, b3_featureShapeB, 1 );
									cand.points[cand.pointCount].triangleIndex = packed;
									cand.pointCount++;
								}
							}
						}

						if ( cand.pointCount == 0 )
						{
							cand.pointCount = 1;
							cand.points[0].point = b3MulAdd( boxPt, 0.5f * sep, normal );
							cand.points[0].separation = sep;
							cand.points[0].pair = b3FeaturePair_single;
							cand.points[0].triangleIndex = packed;
						}
						b3VoxPushCand( out, &cand );
					}
				}
			}
		}
	}
}

static uint8_t b3VoxComputeRectConvexEdges( const b3VoxelData* data, int wAxis, int wSign, int uAxis, int vAxis,
											int w, int u0, int u1, int v0, int v1, int hu0, int hu1, int hv0, int hv1,
											uint8_t checkMask )
{
	uint8_t anyMask = 0u;
	uint8_t allMask = 0u;
	int c[3], cf[3];
	const int eStarts[4] = { hv0, hv0, hu0, hu0 };
	const int eEnds[4] = { hv1, hv1, hu1, hu1 };
	const int eCoords[4] = { u0 - 1, u1, v0 - 1, v1 };
	const int eAxes[4] = { uAxis, uAxis, vAxis, vAxis };
	const int sAxes[4] = { vAxis, vAxis, uAxis, uAxis };
	const uint8_t eBits[4] = { B3_RECT_EDGE_NEG_U, B3_RECT_EDGE_POS_U, B3_RECT_EDGE_NEG_V, B3_RECT_EDGE_POS_V };

	for ( int e = 0; e < 4; ++e )
	{
		if ( !( checkMask & eBits[e] ) )
		{
			continue;
		}
		bool anyC = false, allC = true;
		int ea = eAxes[e], sa = sAxes[e], ec = eCoords[e];
		for ( int s = eStarts[e]; s < eEnds[e]; ++s )
		{
			c[wAxis] = w; c[ea] = ec; c[sa] = s;
			cf[wAxis] = w + wSign; cf[ea] = ec; cf[sa] = s;
			bool cvx = !b3VoxelGetCellHalo( data, c[0], c[1], c[2] ) && !b3VoxelGetCellHalo( data, cf[0], cf[1], cf[2] );
			anyC |= cvx;
			allC &= cvx;
		}
		if ( anyC ) anyMask |= eBits[e];
		if ( allC && eStarts[e] < eEnds[e] ) allMask |= eBits[e];
	}

	return (uint8_t)( anyMask | ( allMask << 4 ) );
}

static inline bool b3VoxInRectVoronoiCone( b3Vec3 n, int wAxis, int wSign, int uAxis, int vAxis, uint8_t convexEdgeMask )
{
	if ( b3VoxVecAxis( n, wAxis ) * (float)wSign < -1.0e-4f )
	{
		return false;
	}
	float nu = b3VoxVecAxis( n, uAxis );
	float nv = b3VoxVecAxis( n, vAxis );
	if ( nu < -1.0e-4f && ( convexEdgeMask & B3_RECT_EDGE_NEG_U ) == 0u )
	{
		return false;
	}
	if ( nu > 1.0e-4f && ( convexEdgeMask & B3_RECT_EDGE_POS_U ) == 0u )
	{
		return false;
	}
	if ( nv < -1.0e-4f && ( convexEdgeMask & B3_RECT_EDGE_NEG_V ) == 0u )
	{
		return false;
	}
	if ( nv > 1.0e-4f && ( convexEdgeMask & B3_RECT_EDGE_POS_V ) == 0u )
	{
		return false;
	}
	return true;
}

static inline bool b3VoxVerifyPointVoronoi( const b3VoxelData* data, int wAxis, int wSign, int uAxis, int vAxis,
											int w, int u0, int u1, int v0, int v1, b3Vec3 pt, b3Vec3 n )
{
	float invH = data->invCellSize;
	int hit[3];
	hit[wAxis] = w;
	hit[uAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxis( pt, uAxis ) - b3VoxVecAxis( data->origin, uAxis ) ) * invH ), u0, u1 - 1 );
	hit[vAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxis( pt, vAxis ) - b3VoxVecAxis( data->origin, vAxis ) ) * invH ), v0, v1 - 1 );

	int s[3] = { 0, 0, 0 };
	s[wAxis] = wSign;
	float nu = b3VoxVecAxis( n, uAxis );
	float nv = b3VoxVecAxis( n, vAxis );
	if ( nu > 1.0e-3f ) s[uAxis] = 1;
	else if ( nu < -1.0e-3f ) s[uAxis] = -1;
	if ( nv > 1.0e-3f ) s[vAxis] = 1;
	else if ( nv < -1.0e-3f ) s[vAxis] = -1;

	uint8_t fmask = b3VoxelCellExposedMaskFast( data, hit[0], hit[1], hit[2] );
	return b3VoxelVoronoiActive( data, hit[0], hit[1], hit[2], fmask, s[0], s[1], s[2] );
}

// True when every cell of rect R in [hu0..hu1) x [hv0..hv1) is exposed on its opposite face (-wSign).
static bool b3VoxRectOppositeExposed( const b3VoxelData* data, int wAxis, int wSign, int uAxis, int vAxis,
									  int w, int hu0, int hu1, int hv0, int hv1 )
{
	int oppW = w - wSign;
	for ( int v = hv0; v < hv1; ++v )
	{
		for ( int u = hu0; u < hu1; ++u )
		{
			int c[3];
			c[wAxis] = oppW;
			c[uAxis] = u;
			c[vAxis] = v;
			if ( b3VoxelGetCellHalo( data, c[0], c[1], c[2] ) )
			{
				return false;
			}
		}
	}
	return true;
}

// Collide one coalesced axis-aligned rectangle R against hullB (direct 4-slab clip or Voronoi-masked SAT).
static void b3CollideHullAndRect( b3VoxelCandList* out, const b3VoxelData* data, const b3HullData* hullB,
								  const b3Vec3* ptsInA, const float* pSoa[3], const b3Vec3* normalsInA,
								  b3Transform xfBtoA, b3AABB hullAABBInA, b3Vec3 hullCenterInA, bool hullCenterSolid,
								  int dirCode, int wAxis, int wSign, int uAxis, int vAxis, int w, int u0, int u1,
								  int v0, int v1, float wPlane, float specDist, float linearSlop )
{
	float h = data->cellSize;
	float invH = data->invCellSize;
	float uMin = b3VoxVecAxis( data->origin, uAxis ) + (float)u0 * h;
	float uMax = b3VoxVecAxis( data->origin, uAxis ) + (float)u1 * h;
	float vMin = b3VoxVecAxis( data->origin, vAxis ) + (float)v0 * h;
	float vMax = b3VoxVecAxis( data->origin, vAxis ) + (float)v1 * h;
	float wBack = wPlane - (float)wSign * h;

	if ( b3VoxVecAxis( hullAABBInA.upperBound, uAxis ) < uMin - specDist ||
		 b3VoxVecAxis( hullAABBInA.lowerBound, uAxis ) > uMax + specDist ||
		 b3VoxVecAxis( hullAABBInA.upperBound, vAxis ) < vMin - specDist ||
		 b3VoxVecAxis( hullAABBInA.lowerBound, vAxis ) > vMax + specDist )
	{
		return;
	}

	float hullMinW = ( wSign > 0 ) ? b3VoxVecAxis( hullAABBInA.lowerBound, wAxis )
								   : -b3VoxVecAxis( hullAABBInA.upperBound, wAxis );
	float hullMaxW = ( wSign > 0 ) ? b3VoxVecAxis( hullAABBInA.upperBound, wAxis )
								   : -b3VoxVecAxis( hullAABBInA.lowerBound, wAxis );
	float signedPlane = (float)wSign * wPlane;
	float signedBack = (float)wSign * wBack;
	float faceSep = hullMinW - signedPlane;
	if ( faceSep > specDist || hullMaxW < signedBack - specDist )
	{
		return;
	}
	if ( !hullCenterSolid && hullMaxW < signedPlane )
	{
		return;
	}
	B3_UNUSED( hullCenterInA );

	float origU = b3VoxVecAxis( data->origin, uAxis );
	float origV = b3VoxVecAxis( data->origin, vAxis );
	int hu0 = 0, hu1 = 0, hv0 = 0, hv1 = 0;
	bool haveRange = false;
	float edgeMargin = specDist + b3MaxFloat( 0.0f, -faceSep );
	uint8_t checkMask = 0u;
	if ( b3VoxVecAxis( hullAABBInA.lowerBound, uAxis ) < uMin + edgeMargin ) checkMask |= B3_RECT_EDGE_NEG_U;
	if ( b3VoxVecAxis( hullAABBInA.upperBound, uAxis ) > uMax - edgeMargin ) checkMask |= B3_RECT_EDGE_POS_U;
	if ( b3VoxVecAxis( hullAABBInA.lowerBound, vAxis ) < vMin + edgeMargin ) checkMask |= B3_RECT_EDGE_NEG_V;
	if ( b3VoxVecAxis( hullAABBInA.upperBound, vAxis ) > vMax - edgeMargin ) checkMask |= B3_RECT_EDGE_POS_V;
	uint8_t edgeMaskPacked = 0u;
	if ( checkMask != 0u )
	{
		hu0 = b3ClampInt( (int)floorf( ( b3VoxVecAxis( hullAABBInA.lowerBound, uAxis ) - specDist - origU ) * invH ), u0, u1 - 1 );
		hu1 = b3ClampInt( (int)floorf( ( b3VoxVecAxis( hullAABBInA.upperBound, uAxis ) + specDist - origU ) * invH ) + 1, u0 + 1, u1 );
		hv0 = b3ClampInt( (int)floorf( ( b3VoxVecAxis( hullAABBInA.lowerBound, vAxis ) - specDist - origV ) * invH ), v0, v1 - 1 );
		hv1 = b3ClampInt( (int)floorf( ( b3VoxVecAxis( hullAABBInA.upperBound, vAxis ) + specDist - origV ) * invH ) + 1, v0 + 1, v1 );
		haveRange = true;
		edgeMaskPacked = b3VoxComputeRectConvexEdges( data, wAxis, wSign, uAxis, vAxis, w, u0, u1, v0, v1, hu0, hu1, hv0, hv1, checkMask );
	}
	uint8_t convexEdgeMask = edgeMaskPacked & 0x0Fu;
	uint8_t allConvexEdgeMask = edgeMaskPacked >> 4;
	b3Vec3 faceNormal = b3_voxelFaceNormals[dirCode];

	// Find minimum hull vertex along faceNormal.
	int vCount = hullB->vertexCount;
	int minVert = 0;
	float minDot = FLT_MAX;
	for ( int i = 0; i < vCount; ++i )
	{
		float d = b3VoxVecAxis( ptsInA[i], wAxis ) * (float)wSign;
		if ( d < minDot )
		{
			minDot = d;
			minVert = i;
		}
	}
	faceSep = minDot - signedPlane;
	if ( faceSep > specDist )
	{
		return;
	}

	// Build 1-cell-thick slab box for SAT separation tests on convex-edged rectangles.
	b3AABB slab;
	float* sLo = &slab.lowerBound.x;
	float* sHi = &slab.upperBound.x;
	sLo[uAxis] = uMin;
	sHi[uAxis] = uMax;
	sLo[vAxis] = vMin;
	sHi[vAxis] = vMax;
	if ( wSign > 0 )
	{
		sLo[wAxis] = wBack;
		sHi[wAxis] = wPlane;
	}
	else
	{
		sLo[wAxis] = wPlane;
		sHi[wAxis] = wBack;
	}

	enum { AXIS_FACE_A, AXIS_FACE_B, AXIS_EDGE } bestKind = AXIS_FACE_A;
	float bestSep = faceSep;
	b3Vec3 bestNormal = faceNormal;
	int bestFaceB = -1;
	int bestEdgeA = -1;
	int bestEdgeB = -1;
	bool yieldToOtherFace = false;

	if ( convexEdgeMask != 0u )
	{
		const float kTieTol = 0.005f * linearSlop;
		if ( allConvexEdgeMask & B3_RECT_EDGE_NEG_U )
		{
			float s = uMin - b3VoxVecAxis( hullAABBInA.upperBound, uAxis );
			if ( s > bestSep + kTieTol ) { bestSep = s; yieldToOtherFace = true; }
		}
		if ( allConvexEdgeMask & B3_RECT_EDGE_POS_U )
		{
			float s = b3VoxVecAxis( hullAABBInA.lowerBound, uAxis ) - uMax;
			if ( s > bestSep + kTieTol ) { bestSep = s; yieldToOtherFace = true; }
		}
		if ( allConvexEdgeMask & B3_RECT_EDGE_NEG_V )
		{
			float s = vMin - b3VoxVecAxis( hullAABBInA.upperBound, vAxis );
			if ( s > bestSep + kTieTol ) { bestSep = s; yieldToOtherFace = true; }
		}
		if ( allConvexEdgeMask & B3_RECT_EDGE_POS_V )
		{
			float s = b3VoxVecAxis( hullAABBInA.lowerBound, vAxis ) - vMax;
			if ( s > bestSep + kTieTol ) { bestSep = s; yieldToOtherFace = true; }
		}
		const b3Plane* localPlanes = b3GetHullPlanes( hullB );
		int fCount = hullB->faceCount;
		for ( int f = 0; f < fCount; ++f )
		{
			// Outward normal from voxel slab R toward hullB is -faceNormalB.
			b3Vec3 n = b3Neg( normalsInA[f] );
			float slabMax = ( n.x >= 0.0f ? slab.upperBound.x : slab.lowerBound.x ) * n.x +
							( n.y >= 0.0f ? slab.upperBound.y : slab.lowerBound.y ) * n.y +
							( n.z >= 0.0f ? slab.upperBound.z : slab.lowerBound.z ) * n.z;
			// Exact O(1) convex support: min_v dot(-faceNormalB, v) = dot(-faceNormalB, xfBtoA.p) - plane.offset.
			float hullMin = b3Dot( n, xfBtoA.p ) - localPlanes[f].offset;
			float sep = hullMin - slabMax;
			if ( sep > specDist )
			{
				return;
			}
			if ( sep <= bestSep + kTieTol )
			{
				continue;
			}
			float nw = b3VoxVecAxis( n, wAxis ) * (float)wSign;
			float nu = b3VoxVecAxis( n, uAxis );
			float nv = b3VoxVecAxis( n, vAxis );
			bool uvConvex = !( ( nu < -1.0e-4f && !( convexEdgeMask & B3_RECT_EDGE_NEG_U ) ) ||
							   ( nu > 1.0e-4f && !( convexEdgeMask & B3_RECT_EDGE_POS_U ) ) ||
							   ( nv < -1.0e-4f && !( convexEdgeMask & B3_RECT_EDGE_NEG_V ) ) ||
							   ( nv > 1.0e-4f && !( convexEdgeMask & B3_RECT_EDGE_POS_V ) ) );
			if ( !uvConvex )
			{
				continue;
			}
			bestSep = sep;
			bestNormal = n;
			bestFaceB = f;
			float absU = b3AbsFloat( nu );
			float absV = b3AbsFloat( nv );
			bool yieldU = ( absU > nw + 1.0e-5f ) || ( b3AbsFloat( absU - nw ) <= 1.0e-5f && uAxis > wAxis );
			bool yieldV = ( absV > nw + 1.0e-5f ) || ( b3AbsFloat( absV - nw ) <= 1.0e-5f && vAxis > wAxis );
			if ( nw < 1.0e-3f || yieldU || yieldV )
			{
				yieldToOtherFace = true;
			}
			else
			{
				yieldToOtherFace = false;
				bestKind = AXIS_FACE_B;
			}
		}

		// Test edge-cross axes E_rect x E_hull using Gauss-map hemisphere culling.
		const b3HullHalfEdge* hullEdges = b3GetHullEdges( hullB );
		int activeEdgeDirs = 0;
		if ( convexEdgeMask & ( B3_RECT_EDGE_NEG_V | B3_RECT_EDGE_POS_V ) ) activeEdgeDirs |= 1; // U edges
		if ( convexEdgeMask & ( B3_RECT_EDGE_NEG_U | B3_RECT_EDGE_POS_U ) ) activeEdgeDirs |= 2; // V edges

		for ( int ea = 0; ea < 2; ++ea )
		{
			if ( ( activeEdgeDirs & ( 1 << ea ) ) == 0 )
			{
				continue;
			}
			int eAxis = ( ea == 0 ) ? uAxis : vAxis;
			int oAxis = ( ea == 0 ) ? vAxis : uAxis;
			b3Vec3 dirA = b3Vec3_zero;
			b3VoxSetVecAxis( &dirA, eAxis, 1.0f );

			for ( int he = 0; he < hullB->edgeCount; he += 2 )
			{
				b3Vec3 nb1 = normalsInA[hullEdges[he].face];
				b3Vec3 nb2 = normalsInA[hullEdges[hullEdges[he].twin].face];
				if ( b3Dot( nb1, faceNormal ) >= 0.0f && b3Dot( nb2, faceNormal ) >= 0.0f )
				{
					continue;
				}
				// Gauss-map arc test: edge can only form a separating axis with cardinal dirA if
				// its adjacent face normals straddle the plane perpendicular to dirA.
				float c1e = b3VoxVecAxis( nb1, eAxis );
				float c2e = b3VoxVecAxis( nb2, eAxis );
				if ( c1e * c2e > 0.0f )
				{
					continue;
				}
				int i0 = hullEdges[he].origin;
				int i1 = hullEdges[hullEdges[he].twin].origin;
				float bw = b3VoxVecAxis( ptsInA[i1], wAxis ) - b3VoxVecAxis( ptsInA[i0], wAxis );
				float bo = b3VoxVecAxis( ptsInA[i1], oAxis ) - b3VoxVecAxis( ptsInA[i0], oAxis );
				float cLenSq = bw * bw + bo * bo;
				if ( cLenSq < 1.0e-6f )
				{
					continue;
				}
				float invLen = 1.0f / sqrtf( cLenSq );
				float nw = bo * invLen;
				float no = -bw * invLen;
				if ( nw * (float)wSign < 0.0f )
				{
					nw = -nw;
					no = -no;
				}
				b3Vec3 n = b3Vec3_zero;
				b3VoxSetVecAxis( &n, wAxis, nw );
				b3VoxSetVecAxis( &n, oAxis, no );
				if ( !b3VoxInRectVoronoiCone( n, wAxis, wSign, uAxis, vAxis, convexEdgeMask ) )
				{
					continue;
				}

				float slabMax = ( nw >= 0.0f ? sHi[wAxis] : sLo[wAxis] ) * nw +
								( no >= 0.0f ? sHi[oAxis] : sLo[oAxis] ) * no;
				const float* pw = pSoa[wAxis];
				const float* po = pSoa[oAxis];
				float hullMin = FLT_MAX;
				for ( int i = 0; i < vCount; ++i )
				{
					float proj = nw * pw[i] + no * po[i];
					if ( proj < hullMin )
					{
						hullMin = proj;
					}
				}
				float sep = hullMin - slabMax;
				if ( sep > specDist )
				{
					return;
				}
				// Favor face axes slightly over edge axes for resting stability.
				if ( sep > bestSep + 0.02f * linearSlop )
				{
					bestSep = sep;
					bestNormal = n;
					bestKind = AXIS_EDGE;
					bestEdgeA = ea;
					bestEdgeB = he;
					float absNw = nw * (float)wSign;
					float absNo = b3AbsFloat( no );
					yieldToOtherFace = ( absNw < 1.0e-3f ) || ( absNo > absNw + 1.0e-5f ) ||
									   ( b3AbsFloat( absNo - absNw ) <= 1.0e-5f && oAxis > wAxis );
				}
			}
		}
	}

	if ( !yieldToOtherFace )
	{
		const float kTieTol = 0.005f * linearSlop;
		float backSep = signedBack - hullMaxW;
		if ( backSep > bestSep + kTieTol )
		{
			if ( !haveRange )
			{
				hu0 = b3ClampInt( (int)floorf( ( b3VoxVecAxis( hullAABBInA.lowerBound, uAxis ) - specDist - origU ) * invH ), u0, u1 - 1 );
				hu1 = b3ClampInt( (int)floorf( ( b3VoxVecAxis( hullAABBInA.upperBound, uAxis ) + specDist - origU ) * invH ) + 1, u0 + 1, u1 );
				hv0 = b3ClampInt( (int)floorf( ( b3VoxVecAxis( hullAABBInA.lowerBound, vAxis ) - specDist - origV ) * invH ), v0, v1 - 1 );
				hv1 = b3ClampInt( (int)floorf( ( b3VoxVecAxis( hullAABBInA.upperBound, vAxis ) + specDist - origV ) * invH ) + 1, v0 + 1, v1 );
			}
			if ( b3VoxRectOppositeExposed( data, wAxis, wSign, uAxis, vAxis, w, hu0, hu1, hv0, hv1 ) )
			{
				yieldToOtherFace = true;
			}
		}
	}

	if ( yieldToOtherFace )
	{
		return;
	}

	const b3HullFace* hullFaces = b3GetHullFaces( hullB );
	const b3HullHalfEdge* hullEdges = b3GetHullEdges( hullB );
	b3VoxelClipVtx buf1[B3_MAX_CLIP_POINTS];
	b3VoxelClipVtx buf2[B3_MAX_CLIP_POINTS];

	if ( bestKind == AXIS_FACE_A )
	{
		// Direct 4-slab clip of hullB's incident face onto coalesced rectangle R.
		b3Vec3 refInB = b3InvRotateVector( xfBtoA.q, faceNormal );
		int incFace = b3FindIncidentFace( hullB, refInB, minVert );
		int startEdge = hullFaces[incFace].edge;
		int eIdx = startEdge;
		int count = 0;
		do
		{
			const b3HullHalfEdge* e = hullEdges + eIdx;
			int nextIdx = e->next;
			const b3HullHalfEdge* ne = hullEdges + nextIdx;
			if ( count < B3_MAX_CLIP_POINTS )
			{
				buf1[count].pos = ptsInA[ne->origin];
				buf1[count].pair = b3MakeFeaturePair( b3_featureShapeB, eIdx & 0xFF, b3_featureShapeB, nextIdx & 0xFF );
				count++;
			}
			eIdx = nextIdx;
		}
		while ( eIdx != startEdge && count < B3_MAX_CLIP_POINTS );

		count = b3VoxClipPolySlab( buf2, buf1, count, uAxis, 1.0f, uMin, 0 );
		count = b3VoxClipPolySlab( buf1, buf2, count, uAxis, -1.0f, uMax, 1 );
		count = b3VoxClipPolySlab( buf2, buf1, count, vAxis, 1.0f, vMin, 2 );
		count = b3VoxClipPolySlab( buf1, buf2, count, vAxis, -1.0f, vMax, 3 );
		if ( count == 0 )
		{
			return;
		}

		b3VoxelCandManifold cand = { 0 };
		cand.normal = faceNormal;
		cand.planeNormal = faceNormal;
		cand.planeOffset = signedPlane;
		cand.sliceIndex = w & 0x1FFF;
		cand.faceCode = (uint8_t)dirCode;
		cand.fromHullFace = false;
		cand.rectBounds = slab;

		// Check if any candidate point exceeds B3_MAX_MANIFOLD_POINTS; keep up to 4 per rectangle via arena cluster later.
		b3LocalManifoldPoint tempPts[B3_MAX_CLIP_POINTS];
		int tempCount = 0;
		for ( int i = 0; i < count && tempCount < B3_MAX_CLIP_POINTS; ++i )
		{
			float sep = b3VoxVecAxis( buf1[i].pos, wAxis ) * (float)wSign - signedPlane;
			if ( sep > specDist )
			{
				continue;
			}
			int c[3];
			c[wAxis] = w;
			c[uAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxis( buf1[i].pos, uAxis ) - b3VoxVecAxis( data->origin, uAxis ) ) * invH ), u0, u1 - 1 );
			c[vAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxis( buf1[i].pos, vAxis ) - b3VoxVecAxis( data->origin, vAxis ) ) * invH ), v0, v1 - 1 );

			b3LocalManifoldPoint* pt = tempPts + tempCount++;
			*pt = (b3LocalManifoldPoint){ 0 };
			pt->point = b3MulSub( buf1[i].pos, 0.5f * sep, faceNormal );
			pt->separation = sep;
			pt->pair = buf1[i].pair;
			pt->triangleIndex = b3PackVoxelHit( data, c[0], c[1], c[2], dirCode );
		}

		if ( tempCount == 0 )
		{
			return;
		}
		if ( tempCount > B3_MAX_MANIFOLD_POINTS )
		{
			tempCount = b3ReduceManifoldCluster( tempPts, tempCount, faceNormal, out->arena );
		}
		cand.pointCount = tempCount;
		memcpy( cand.points, tempPts, (size_t)tempCount * sizeof( b3LocalManifoldPoint ) );
		b3VoxPushCand( out, &cand );
		return;
	}

	if ( bestKind == AXIS_FACE_B && bestFaceB >= 0 )
	{
		// Clip rectangle R's 4 corners against hullB reference face side planes.
		b3Vec3 rCorners[4];
		for ( int i = 0; i < 4; ++i )
		{
			b3Vec3 p = b3Vec3_zero;
			b3VoxSetVecAxis( &p, wAxis, wPlane );
			b3VoxSetVecAxis( &p, uAxis, ( i == 1 || i == 2 ) ? uMax : uMin );
			b3VoxSetVecAxis( &p, vAxis, ( i == 2 || i == 3 ) ? vMax : vMin );
			rCorners[i] = p;
		}
		for ( int i = 0; i < 4; ++i )
		{
			buf1[i].pos = rCorners[i];
			buf1[i].pair = b3MakeFeaturePair( b3_featureShapeA, i, b3_featureShapeA, ( i + 1 ) & 3 );
		}
		int count = 4;

		b3Vec3 refFaceN = normalsInA[bestFaceB];
		int startEdge = hullFaces[bestFaceB].edge;
		int eIdx = startEdge;
		b3Vec3 refOrigin = ptsInA[hullEdges[startEdge].origin];
		b3Plane refPlane = b3MakePlaneFromNormalAndPoint( refFaceN, refOrigin );

		const b3VoxelClipVtx* src = buf1;
		b3VoxelClipVtx* dst = buf2;
		do
		{
			const b3HullHalfEdge* e = hullEdges + eIdx;
			int nextIdx = e->next;
			b3Vec3 vA = ptsInA[e->origin];
			b3Vec3 vB = ptsInA[hullEdges[nextIdx].origin];
			b3Vec3 sideN = b3Cross( b3Sub( vB, vA ), refFaceN );
			float sLenSq = b3Dot( sideN, sideN );
			if ( sLenSq > 1.0e-12f )
			{
				b3Plane clipP = b3MakePlaneFromNormalAndPoint( b3MulSV( 1.0f / sqrtf( sLenSq ), sideN ), vA );
				count = b3VoxClipPolyPlane( dst, src, count, clipP, eIdx & 0xFF );
				const b3VoxelClipVtx* tmp = src;
				src = dst;
				dst = (b3VoxelClipVtx*)tmp;
			}
			eIdx = nextIdx;
		}
		while ( eIdx != startEdge && count > 0 );

		if ( count == 0 )
		{
			return;
		}

		b3LocalManifoldPoint tempPts[B3_MAX_CLIP_POINTS];
		int tempCount = 0;
		for ( int i = 0; i < count && tempCount < B3_MAX_CLIP_POINTS; ++i )
		{
			float sep = b3PlaneSeparation( refPlane, src[i].pos );
			if ( sep > specDist )
			{
				continue;
			}
			if ( !b3VoxVerifyPointVoronoi( data, wAxis, wSign, uAxis, vAxis, w, u0, u1, v0, v1, src[i].pos, bestNormal ) )
			{
				continue;
			}
			int c[3];
			c[wAxis] = w;
			c[uAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxis( src[i].pos, uAxis ) - b3VoxVecAxis( data->origin, uAxis ) ) * invH ), u0, u1 - 1 );
			c[vAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxis( src[i].pos, vAxis ) - b3VoxVecAxis( data->origin, vAxis ) ) * invH ), v0, v1 - 1 );

			int nuOn = b3AbsFloat( b3VoxVecAxis( bestNormal, uAxis ) ) > 1.0e-3f;
			int nvOn = b3AbsFloat( b3VoxVecAxis( bestNormal, vAxis ) ) > 1.0e-3f;
			int fc = ( nuOn && nvOn ) ? b3_voxelFaceCornerOrInterior : b3_voxelFaceConvexEdge;

			b3LocalManifoldPoint* pt = tempPts + tempCount++;
			*pt = (b3LocalManifoldPoint){ 0 };
			pt->point = b3MulAdd( src[i].pos, 0.5f * sep, bestNormal );
			pt->separation = sep;
			pt->pair = src[i].pair;
			pt->triangleIndex = b3PackVoxelHit( data, c[0], c[1], c[2], fc );
		}
		if ( tempCount == 0 )
		{
			return;
		}
		if ( tempCount > B3_MAX_MANIFOLD_POINTS )
		{
			tempCount = b3ReduceManifoldCluster( tempPts, tempCount, bestNormal, out->arena );
		}

		b3VoxelCandManifold cand = { 0 };
		cand.normal = bestNormal;
		cand.pointCount = tempCount;
		memcpy( cand.points, tempPts, (size_t)tempCount * sizeof( b3LocalManifoldPoint ) );
		cand.planeNormal = bestNormal;
		cand.planeOffset = b3Dot( bestNormal, tempPts[0].point );
		cand.sliceIndex = w & 0x1FFF;
		cand.faceCode = (uint8_t)b3_voxelFaceConvexEdge;
		cand.fromHullFace = true;
		cand.rectBounds = slab;
		b3VoxPushCand( out, &cand );
		return;
	}

	if ( bestKind == AXIS_EDGE && bestEdgeA >= 0 && bestEdgeB >= 0 )
	{
		// Pick the active perimeter edge of R supporting bestNormal.
		b3Vec3 a0 = b3Vec3_zero, a1 = b3Vec3_zero;
		b3VoxSetVecAxis( &a0, wAxis, wPlane );
		b3VoxSetVecAxis( &a1, wAxis, wPlane );
		if ( bestEdgeA == 0 )
		{
			float vPick = b3VoxVecAxis( bestNormal, vAxis ) >= 0.0f ? vMax : vMin;
			b3VoxSetVecAxis( &a0, uAxis, uMin ); b3VoxSetVecAxis( &a0, vAxis, vPick );
			b3VoxSetVecAxis( &a1, uAxis, uMax ); b3VoxSetVecAxis( &a1, vAxis, vPick );
		}
		else
		{
			float uPick = b3VoxVecAxis( bestNormal, uAxis ) >= 0.0f ? uMax : uMin;
			b3VoxSetVecAxis( &a0, uAxis, uPick ); b3VoxSetVecAxis( &a0, vAxis, vMin );
			b3VoxSetVecAxis( &a1, uAxis, uPick ); b3VoxSetVecAxis( &a1, vAxis, vMax );
		}

		// When a flat face of hullB sits across the active rectangle edge (e.g. a crate resting
		// across a 1-cell stair step with slight roll), clip the edge against that face's extruded
		// side prism so both contact endpoints are emitted with exact per-point separation instead
		// of ping-ponging a single skew-edge point between parallel hull edges.
		int incFace = -1;
		float minDotInc = FLT_MAX;
		for ( int f = 0; f < hullB->faceCount; ++f )
		{
			float d = b3Dot( normalsInA[f], bestNormal );
			if ( d < minDotInc )
			{
				minDotInc = d;
				incFace = f;
			}
		}

		if ( incFace >= 0 && minDotInc < -0.90f )
		{
			b3Vec3 incN = normalsInA[incFace];
			int startEdge = hullFaces[incFace].edge;
			int eIdx = startEdge;
			b3Vec3 incOrigin = ptsInA[hullEdges[startEdge].origin];
			b3Vec3 prismN = b3Neg( bestNormal );
			float t0 = 0.0f, t1 = 1.0f;
			int feat0 = 0xFE, feat1 = 0xFF;
			bool clippedOut = false;

			do
			{
				const b3HullHalfEdge* e = hullEdges + eIdx;
				int nextIdx = e->next;
				b3Vec3 vA = ptsInA[e->origin];
				b3Vec3 vB = ptsInA[hullEdges[nextIdx].origin];
				b3Vec3 sideN = b3Cross( b3Sub( vB, vA ), prismN );
				float sLenSq = b3Dot( sideN, sideN );
				if ( sLenSq > 1.0e-12f )
				{
					float d0 = b3Dot( sideN, b3Sub( a0, vA ) );
					float d1 = b3Dot( sideN, b3Sub( a1, vA ) );
					if ( d0 > 0.0f && d1 > 0.0f )
					{
						clippedOut = true;
						break;
					}
					if ( d0 > 0.0f && d1 <= 0.0f )
					{
						float t = d0 / ( d0 - d1 );
						if ( t > t0 ) { t0 = t; feat0 = eIdx & 0xFF; }
					}
					else if ( d0 <= 0.0f && d1 > 0.0f )
					{
						float t = d0 / ( d0 - d1 );
						if ( t < t1 ) { t1 = t; feat1 = eIdx & 0xFF; }
					}
					if ( t0 > t1 )
					{
						clippedOut = true;
						break;
					}
				}
				eIdx = nextIdx;
			}
			while ( eIdx != startEdge );

			if ( !clippedOut && t0 <= t1 )
			{
				b3LocalManifoldPoint tempPts[2];
				int tempCount = 0;
				float denom = -minDotInc;
				float ts[2] = { t0, t1 };
				int feats[2] = { feat0, feat1 };
				int endCount = ( t1 - t0 > 1.0e-3f ) ? 2 : 1;
				for ( int k = 0; k < endCount; ++k )
				{
					b3Vec3 pA = b3Lerp( a0, a1, ts[k] );
					float sep = b3Dot( incN, b3Sub( pA, incOrigin ) ) / denom;
					if ( sep > specDist )
					{
						continue;
					}
					if ( !b3VoxVerifyPointVoronoi( data, wAxis, wSign, uAxis, vAxis, w, u0, u1, v0, v1, pA, bestNormal ) )
					{
						continue;
					}
					int c[3];
					c[wAxis] = w;
					c[uAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxis( pA, uAxis ) - b3VoxVecAxis( data->origin, uAxis ) ) * invH ), u0, u1 - 1 );
					c[vAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxis( pA, vAxis ) - b3VoxVecAxis( data->origin, vAxis ) ) * invH ), v0, v1 - 1 );

					b3LocalManifoldPoint* pt = tempPts + tempCount++;
					*pt = (b3LocalManifoldPoint){ 0 };
					pt->point = b3MulAdd( pA, 0.5f * sep, bestNormal );
					pt->separation = sep;
					pt->pair = b3MakeFeaturePair( b3_featureShapeA, bestEdgeA & 0xFF, b3_featureShapeB, feats[k] );
					pt->triangleIndex = b3PackVoxelHit( data, c[0], c[1], c[2], b3_voxelFaceConvexEdge );
				}
				if ( tempCount > 0 )
				{
					b3VoxelCandManifold cand = { 0 };
					cand.normal = bestNormal;
					cand.pointCount = tempCount;
					memcpy( cand.points, tempPts, (size_t)tempCount * sizeof( b3LocalManifoldPoint ) );
					cand.planeNormal = bestNormal;
					cand.planeOffset = b3Dot( bestNormal, tempPts[0].point );
					cand.sliceIndex = w & 0x1FFF;
					cand.faceCode = (uint8_t)b3_voxelFaceConvexEdge;
					cand.fromHullFace = false;
					cand.rectBounds = slab;
					b3VoxPushCand( out, &cand );
					return;
				}
			}
		}

		b3Vec3 b0 = ptsInA[hullEdges[bestEdgeB].origin];
		b3Vec3 b1 = ptsInA[hullEdges[hullEdges[bestEdgeB].twin].origin];
		b3Vec3 pA, pB;
		if ( !b3VoxClosestEdgePair( a0, a1, b0, b1, &pA, &pB ) )
		{
			return;
		}
		if ( !b3VoxVerifyPointVoronoi( data, wAxis, wSign, uAxis, vAxis, w, u0, u1, v0, v1, pA, bestNormal ) )
		{
			return;
		}

		int c[3];
		c[wAxis] = w;
		c[uAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxis( pA, uAxis ) - b3VoxVecAxis( data->origin, uAxis ) ) * invH ), u0, u1 - 1 );
		c[vAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxis( pA, vAxis ) - b3VoxVecAxis( data->origin, vAxis ) ) * invH ), v0, v1 - 1 );

		b3VoxelCandManifold cand = { 0 };
		cand.normal = bestNormal;
		cand.pointCount = 1;
		cand.points[0].point = b3Lerp( pA, pB, 0.5f );
		cand.points[0].separation = b3Dot( b3Sub( pB, pA ), bestNormal );
		cand.points[0].pair = b3MakeFeaturePair( b3_featureShapeA, bestEdgeA & 0xFF, b3_featureShapeB, bestEdgeB & 0xFF );
		cand.points[0].triangleIndex = b3PackVoxelHit( data, c[0], c[1], c[2], b3_voxelFaceConvexEdge );
		cand.planeNormal = bestNormal;
		cand.planeOffset = b3Dot( bestNormal, pA );
		cand.sliceIndex = w & 0x1FFF;
		cand.faceCode = (uint8_t)b3_voxelFaceConvexEdge;
		cand.fromHullFace = false;
		cand.rectBounds = slab;
		b3VoxPushCand( out, &cand );
	}
}

// Gather candidate hull-vs-voxel manifolds using query-window greedy 2D coplanar face coalescing.
void b3GatherVoxelHullCandidates( b3VoxelCandList* out, const b3VoxelData* data, const b3HullData* hullB,
										 b3Transform xfBtoA, float specDist, float linearSlop )
{
	int vCount = hullB->vertexCount;
	int fCount = hullB->faceCount;
	b3Vec3 ptsInA[B3_MAX_HULL_VERTICES];
	float pX[B3_MAX_HULL_VERTICES], pY[B3_MAX_HULL_VERTICES], pZ[B3_MAX_HULL_VERTICES];
	const float* pSoa[3] = { pX, pY, pZ };
	b3Vec3 normalsInA[B3_MAX_HULL_FACES];
	const b3Vec3* localPts = b3GetHullPoints( hullB );
	const b3Plane* localPlanes = b3GetHullPlanes( hullB );
	b3Matrix3 rot = b3MakeMatrixFromQuat( xfBtoA.q );

	b3FloatW4 tx = b3SplatW4( xfBtoA.p.x );
	b3FloatW4 ty = b3SplatW4( xfBtoA.p.y );
	b3FloatW4 tz = b3SplatW4( xfBtoA.p.z );
	b3FloatW4 rxx = b3SplatW4( rot.cx.x ), rxy = b3SplatW4( rot.cy.x ), rxz = b3SplatW4( rot.cz.x );
	b3FloatW4 ryx = b3SplatW4( rot.cx.y ), ryy = b3SplatW4( rot.cy.y ), ryz = b3SplatW4( rot.cz.y );
	b3FloatW4 rzx = b3SplatW4( rot.cx.z ), rzy = b3SplatW4( rot.cy.z ), rzz = b3SplatW4( rot.cz.z );
	b3FloatW4 minX = b3SplatW4( FLT_MAX ), minY = b3SplatW4( FLT_MAX ), minZ = b3SplatW4( FLT_MAX );
	b3FloatW4 maxX = b3SplatW4( -FLT_MAX ), maxY = b3SplatW4( -FLT_MAX ), maxZ = b3SplatW4( -FLT_MAX );

	int i = 0;
	for ( ; i + 4 <= vCount; i += 4 )
	{
		b3FloatW4 lx = b3SetW4( localPts[i].x, localPts[i + 1].x, localPts[i + 2].x, localPts[i + 3].x );
		b3FloatW4 ly = b3SetW4( localPts[i].y, localPts[i + 1].y, localPts[i + 2].y, localPts[i + 3].y );
		b3FloatW4 lz = b3SetW4( localPts[i].z, localPts[i + 1].z, localPts[i + 2].z, localPts[i + 3].z );

		b3FloatW4 wx = b3AddW4( tx, b3MulAddW4( b3MulAddW4( b3MulW4( rxx, lx ), rxy, ly ), rxz, lz ) );
		b3FloatW4 wy = b3AddW4( ty, b3MulAddW4( b3MulAddW4( b3MulW4( ryx, lx ), ryy, ly ), ryz, lz ) );
		b3FloatW4 wz = b3AddW4( tz, b3MulAddW4( b3MulAddW4( b3MulW4( rzx, lx ), rzy, ly ), rzz, lz ) );

		b3StoreW4( pX + i, wx );
		b3StoreW4( pY + i, wy );
		b3StoreW4( pZ + i, wz );

		minX = b3MinW4( minX, wx );
		minY = b3MinW4( minY, wy );
		minZ = b3MinW4( minZ, wz );
		maxX = b3MaxW4( maxX, wx );
		maxY = b3MaxW4( maxY, wy );
		maxZ = b3MaxW4( maxZ, wz );

		ptsInA[i] = (b3Vec3){ pX[i], pY[i], pZ[i] };
		ptsInA[i + 1] = (b3Vec3){ pX[i + 1], pY[i + 1], pZ[i + 1] };
		ptsInA[i + 2] = (b3Vec3){ pX[i + 2], pY[i + 2], pZ[i + 2] };
		ptsInA[i + 3] = (b3Vec3){ pX[i + 3], pY[i + 3], pZ[i + 3] };
	}

	float mnX[4], mnY[4], mnZ[4], mxX[4], mxY[4], mxZ[4];
	b3StoreW4( mnX, minX );
	b3StoreW4( mnY, minY );
	b3StoreW4( mnZ, minZ );
	b3StoreW4( mxX, maxX );
	b3StoreW4( mxY, maxY );
	b3StoreW4( mxZ, maxZ );

	b3AABB hullAABB = { { FLT_MAX, FLT_MAX, FLT_MAX }, { -FLT_MAX, -FLT_MAX, -FLT_MAX } };
	for ( int k = 0; k < 4; ++k )
	{
		hullAABB.lowerBound.x = b3MinFloat( hullAABB.lowerBound.x, mnX[k] );
		hullAABB.lowerBound.y = b3MinFloat( hullAABB.lowerBound.y, mnY[k] );
		hullAABB.lowerBound.z = b3MinFloat( hullAABB.lowerBound.z, mnZ[k] );
		hullAABB.upperBound.x = b3MaxFloat( hullAABB.upperBound.x, mxX[k] );
		hullAABB.upperBound.y = b3MaxFloat( hullAABB.upperBound.y, mxY[k] );
		hullAABB.upperBound.z = b3MaxFloat( hullAABB.upperBound.z, mxZ[k] );
	}
	for ( ; i < vCount; ++i )
	{
		b3Vec3 p = b3Add( xfBtoA.p, b3MulMV( rot, localPts[i] ) );
		ptsInA[i] = p;
		pX[i] = p.x;
		pY[i] = p.y;
		pZ[i] = p.z;
		hullAABB.lowerBound = b3Min( hullAABB.lowerBound, p );
		hullAABB.upperBound = b3Max( hullAABB.upperBound, p );
	}
	b3Vec3 sVec = { specDist, specDist, specDist };
	b3AABB qBox = { b3Sub( hullAABB.lowerBound, sVec ), b3Add( hullAABB.upperBound, sVec ) };
	if ( !b3AABB_Overlaps( qBox, data->tightLocalAABB ) )
	{
		return;
	}

	float h = data->cellSize;
	float invH = data->invCellSize;
	int lo[3] = {
		b3MaxInt( 0, (int)floorf( ( qBox.lowerBound.x - data->origin.x ) * invH ) ),
		b3MaxInt( 0, (int)floorf( ( qBox.lowerBound.y - data->origin.y ) * invH ) ),
		b3MaxInt( 0, (int)floorf( ( qBox.lowerBound.z - data->origin.z ) * invH ) ),
	};
	int hi[3] = {
		b3MinInt( data->cellCountX - 1, (int)floorf( ( qBox.upperBound.x - data->origin.x ) * invH ) ),
		b3MinInt( data->cellCountY - 1, (int)floorf( ( qBox.upperBound.y - data->origin.y ) * invH ) ),
		b3MinInt( data->cellCountZ - 1, (int)floorf( ( qBox.upperBound.z - data->origin.z ) * invH ) ),
	};
	if ( lo[0] > hi[0] || lo[1] > hi[1] || lo[2] > hi[2] )
	{
		return;
	}

	b3Vec3 hullCenterInA = b3TransformPoint( xfBtoA, hullB->center );
	int ccx = (int)floorf( ( hullCenterInA.x - data->origin.x ) * invH );
	int ccy = (int)floorf( ( hullCenterInA.y - data->origin.y ) * invH );
	int ccz = (int)floorf( ( hullCenterInA.z - data->origin.z ) * invH );
	bool hullCenterSolid = b3VoxelGetCellHalo( data, ccx, ccy, ccz );

	uint64_t activeSlices[6];
	if ( !b3VoxelActiveFaceSlices( data, lo, hi, activeSlices ) )
	{
		return;
	}
	for ( int f = 0; f < fCount; ++f )
	{
		normalsInA[f] = b3MulMV( rot, localPlanes[f].normal );
	}

	for ( int d = 0; d < 6; ++d )
	{
		uint64_t wBits = activeSlices[d];
		if ( wBits == 0ULL )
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
		bool useBits = ( w1 - w0 ) < 64;

		float hullMinW = ( wSign > 0 ) ? b3VoxVecAxis( hullAABB.lowerBound, wAxis ) : -b3VoxVecAxis( hullAABB.upperBound, wAxis );
		float hullMaxW = ( wSign > 0 ) ? b3VoxVecAxis( hullAABB.upperBound, wAxis ) : -b3VoxVecAxis( hullAABB.lowerBound, wAxis );

		for ( int w = w0; w <= w1; ++w )
		{
			if ( useBits )
			{
				if ( wBits == 0ULL ) break;
				int bit = (int)b3CTZ64( wBits );
				wBits &= wBits - 1ULL;
				w = w0 + bit;
				if ( w > w1 ) break;
			}
			float wPlane = b3VoxVecAxis( data->origin, wAxis ) + (float)( w + ( wSign > 0 ? 1 : 0 ) ) * h;
			float signedPlane = (float)wSign * wPlane;
			float signedBack = signedPlane - h;
			if ( hullMinW - signedPlane > specDist || hullMaxW < signedBack - specDist )
			{
				continue;
			}
			if ( !hullCenterSolid && hullMaxW < signedPlane )
			{
				continue;
			}

			for ( int vTile = v0All; vTile <= v1All; vTile += 32 )
			{
				int vEnd = b3MinInt( v1All, vTile + 31 );
				int vLen = vEnd - vTile + 1;
				for ( int uTile = u0All; uTile <= u1All; uTile += 32 )
				{
					int uEnd = b3MinInt( u1All, uTile + 31 );
					int uLen = uEnd - uTile + 1;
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

							b3CollideHullAndRect( out, data, hullB, ptsInA, pSoa, normalsInA, xfBtoA, hullAABB, hullCenterInA,
												  hullCenterSolid, d, wAxis, wSign, uAxis, vAxis, w, uTile + du0,
												  uTile + du0 + runLen, vTile + dv, vTile + dv1, wPlane, specDist,
												  linearSlop );
						}
					}
				}
			}
		}
	}
}

