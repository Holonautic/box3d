// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "voxel.h"
#include "voxel_internal.h"

#include "ctz.h"
#include "math_internal.h"
#include "shape.h"

#include "box3d/constants.h"
#include "box3d/math_functions.h"

#include <float.h>
#include <math.h>
#include <string.h>

static inline float b3VoxVecAxisQ( b3Vec3 v, int axis )
{
	return axis == 0 ? v.x : ( axis == 1 ? v.y : v.z );
}

static inline void b3VoxSetVecAxisQ( b3Vec3* v, int axis, float val )
{
	if ( axis == 0 ) v->x = val;
	else if ( axis == 1 ) v->y = val;
	else v->z = val;
}

static float b3VoxSegmentToRect( b3Vec3 p1, b3Vec3 p2, int wAxis, int uAxis, int vAxis, float wPlane,
								  float uMin, float uMax, float vMin, float vMax, b3Vec3* outSeg, b3Vec3* outRect )
{
	b3Vec3 d = b3Sub( p2, p1 );
	float p1w = b3VoxVecAxisQ( p1, wAxis );
	float dw = b3VoxVecAxisQ( d, wAxis );
	if ( b3AbsFloat( dw ) > 1.0e-12f )
	{
		float t = ( wPlane - p1w ) / dw;
		if ( t >= 0.0f && t <= 1.0f )
		{
			b3Vec3 hp = b3MulAdd( p1, t, d );
			float hu = b3VoxVecAxisQ( hp, uAxis );
			float hv = b3VoxVecAxisQ( hp, vAxis );
			if ( hu >= uMin && hu <= uMax && hv >= vMin && hv <= vMax )
			{
				*outSeg = hp;
				*outRect = hp;
				return 0.0f;
			}
		}
	}
	else if ( b3AbsFloat( p1w - wPlane ) <= 1.0e-12f )
	{
		float u1 = b3VoxVecAxisQ( p1, uAxis ), v1 = b3VoxVecAxisQ( p1, vAxis );
		if ( u1 >= uMin && u1 <= uMax && v1 >= vMin && v1 <= vMax )
		{
			*outSeg = p1;
			*outRect = p1;
			return 0.0f;
		}
	}

	b3Vec3 bestS = p1;
	b3Vec3 bestR = b3Vec3_zero;
	b3VoxSetVecAxisQ( &bestR, wAxis, wPlane );
	b3VoxSetVecAxisQ( &bestR, uAxis, b3ClampFloat( b3VoxVecAxisQ( p1, uAxis ), uMin, uMax ) );
	b3VoxSetVecAxisQ( &bestR, vAxis, b3ClampFloat( b3VoxVecAxisQ( p1, vAxis ), vMin, vMax ) );
	float bestD2 = b3DistanceSquared( p1, bestR );

	b3Vec3 r2 = b3Vec3_zero;
	b3VoxSetVecAxisQ( &r2, wAxis, wPlane );
	b3VoxSetVecAxisQ( &r2, uAxis, b3ClampFloat( b3VoxVecAxisQ( p2, uAxis ), uMin, uMax ) );
	b3VoxSetVecAxisQ( &r2, vAxis, b3ClampFloat( b3VoxVecAxisQ( p2, vAxis ), vMin, vMax ) );
	float d2 = b3DistanceSquared( p2, r2 );
	if ( d2 < bestD2 )
	{
		bestD2 = d2;
		bestS = p2;
		bestR = r2;
	}

	// Fast exit when both segment endpoints project inside the rectangle footprint.
	float p1u = b3VoxVecAxisQ( p1, uAxis ), p1v = b3VoxVecAxisQ( p1, vAxis );
	float p2u = b3VoxVecAxisQ( p2, uAxis ), p2v = b3VoxVecAxisQ( p2, vAxis );
	if ( p1u >= uMin && p1u <= uMax && p1v >= vMin && p1v <= vMax &&
		 p2u >= uMin && p2u <= uMax && p2v >= vMin && p2v <= vMax )
	{
		*outSeg = bestS;
		*outRect = bestR;
		return sqrtf( bestD2 );
	}

	// Only 4 perimeter edges of the 2D rectangle.
	b3Vec3 c00 = b3Vec3_zero, c10 = b3Vec3_zero, c11 = b3Vec3_zero, c01 = b3Vec3_zero;
	b3VoxSetVecAxisQ( &c00, wAxis, wPlane ); b3VoxSetVecAxisQ( &c00, uAxis, uMin ); b3VoxSetVecAxisQ( &c00, vAxis, vMin );
	b3VoxSetVecAxisQ( &c10, wAxis, wPlane ); b3VoxSetVecAxisQ( &c10, uAxis, uMax ); b3VoxSetVecAxisQ( &c10, vAxis, vMin );
	b3VoxSetVecAxisQ( &c11, wAxis, wPlane ); b3VoxSetVecAxisQ( &c11, uAxis, uMax ); b3VoxSetVecAxisQ( &c11, vAxis, vMax );
	b3VoxSetVecAxisQ( &c01, wAxis, wPlane ); b3VoxSetVecAxisQ( &c01, uAxis, uMin ); b3VoxSetVecAxisQ( &c01, vAxis, vMax );
	const b3Vec3 ev[4][2] = { { c00, c10 }, { c10, c11 }, { c11, c01 }, { c01, c00 } };
	for ( int e = 0; e < 4; ++e )
	{
		b3Vec3 ea = ev[e][0], eb = ev[e][1];
		b3Vec3 d2e = b3Sub( eb, ea );
		b3Vec3 r = b3Sub( p1, ea );
		float a = b3Dot( d, d );
		float ee = b3Dot( d2e, d2e );
		float f = b3Dot( d2e, r );
		float s = 0.0f, t = 0.0f;
		if ( a <= 1.0e-12f ) { t = b3ClampFloat( f / ee, 0.0f, 1.0f ); }
		else
		{
			float cc = b3Dot( d, r );
			float bb = b3Dot( d, d2e );
			float denom = a * ee - bb * bb;
			s = denom > 1.0e-12f * a * ee ? b3ClampFloat( ( bb * f - cc * ee ) / denom, 0.0f, 1.0f ) : 0.0f;
			t = ( bb * s + f ) / ee;
			if ( t < 0.0f ) { t = 0.0f; s = b3ClampFloat( -cc / a, 0.0f, 1.0f ); }
			else if ( t > 1.0f ) { t = 1.0f; s = b3ClampFloat( ( bb - cc ) / a, 0.0f, 1.0f ); }
		}
		b3Vec3 cs = b3MulAdd( p1, s, d );
		b3Vec3 cr = b3MulAdd( ea, t, d2e );
		float ed2 = b3DistanceSquared( cs, cr );
		if ( ed2 < bestD2 )
		{
			bestD2 = ed2;
			bestS = cs;
			bestR = cr;
		}
	}

	*outSeg = bestS;
	*outRect = bestR;
	return sqrtf( bestD2 );
}

// Fast brick-pruned mover collision emitting greedy-coalesced coplanar rectangle planes.
int b3CollideMoverAndVoxelAbove( b3PlaneResult* planes, int capacity, const b3VoxelData* data, const b3Capsule* mover,
								 float minY )
{
	if ( capacity <= 0 || data == NULL || data->solidCellCount <= 0 )
	{
		return 0;
	}

	float radius = mover->radius;
	b3Vec3 rVec = { radius, radius, radius };
	b3AABB moverBox = {
		b3Sub( b3Min( mover->center1, mover->center2 ), rVec ),
		b3Add( b3Max( mover->center1, mover->center2 ), rVec ),
	};
	if ( !b3AABB_Overlaps( moverBox, data->tightLocalAABB ) )
	{
		return 0;
	}

	float h = data->cellSize;
	float invH = data->invCellSize;
	int ix0 = b3MaxInt( 0, (int)floorf( ( moverBox.lowerBound.x - data->origin.x ) * invH ) );
	int iy0 = b3MaxInt( 0, (int)floorf( ( moverBox.lowerBound.y - data->origin.y ) * invH ) );
	int iz0 = b3MaxInt( 0, (int)floorf( ( moverBox.lowerBound.z - data->origin.z ) * invH ) );
	int ix1 = b3MinInt( data->cellCountX - 1, (int)floorf( ( moverBox.upperBound.x - data->origin.x ) * invH ) );
	int iy1 = b3MinInt( data->cellCountY - 1, (int)floorf( ( moverBox.upperBound.y - data->origin.y ) * invH ) );
	int iz1 = b3MinInt( data->cellCountZ - 1, (int)floorf( ( moverBox.upperBound.z - data->origin.z ) * invH ) );

	if ( minY > -FLT_MAX )
	{
		int minCellY = (int)ceilf( ( minY - 1.0e-4f - data->origin.y ) * invH ) - 1;
		iy0 = b3MaxInt( iy0, minCellY );
	}
	if ( ix0 > ix1 || iy0 > iy1 || iz0 > iz1 )
	{
		return 0;
	}

	int lo[3] = { ix0, iy0, iz0 };
	int hi[3] = { ix1, iy1, iz1 };
	uint64_t activeSlices[6];
	if ( !b3VoxelActiveFaceSlices( data, lo, hi, activeSlices ) )
	{
		return 0;
	}
	int planeCount = 0;

	// For each cardinal direction d = 0..5, coalesce exposed faces into 2D rectangles per active slice w.
	for ( int d = 0; d < 6 && planeCount < capacity; ++d )
	{
		int wAxis = d >> 1;
		int wSign = ( ( d & 1 ) == 0 ) ? 1 : -1;
		int uAxis = ( wAxis == 0 ) ? 1 : 0;
		int vAxis = ( wAxis == 2 ) ? 1 : 2;

		int w0 = lo[wAxis], w1 = hi[wAxis];
		int u0All = lo[uAxis], u1All = hi[uAxis];
		int v0All = lo[vAxis], v1All = hi[vAxis];
		bool useBits = ( w1 - w0 ) < 64;
		uint64_t wBits = activeSlices[d];
		if ( wBits == 0ULL )
		{
			continue;
		}

		for ( int w = w0; w <= w1 && planeCount < capacity; ++w )
		{
			if ( useBits )
			{
				if ( wBits == 0ULL ) break;
				int bit = (int)b3CTZ64( wBits );
				wBits &= wBits - 1ULL;
				w = w0 + bit;
				if ( w > w1 ) break;
			}
			float planeCoord = b3VoxVecAxisQ( data->origin, wAxis ) + (float)( w + ( wSign > 0 ? 1 : 0 ) ) * h;
			// Cull faces whose plane is behind both capsule centers (backside) or beyond radius.
			float c1w = b3VoxVecAxisQ( mover->center1, wAxis );
			float c2w = b3VoxVecAxisQ( mover->center2, wAxis );
			float minDistW = b3MinFloat( ( c1w - planeCoord ) * (float)wSign, ( c2w - planeCoord ) * (float)wSign );
			if ( minDistW > radius )
			{
				continue;
			}
			float maxDistW = b3MaxFloat( ( c1w - planeCoord ) * (float)wSign, ( c2w - planeCoord ) * (float)wSign );
			if ( maxDistW < 0.0f )
			{
				continue;
			}

			for ( int vTile = v0All; vTile <= v1All && planeCount < capacity; vTile += 32 )
			{
				int vEnd = b3MinInt( v1All, vTile + 31 );
				int vLen = vEnd - vTile + 1;
				for ( int uTile = u0All; uTile <= u1All && planeCount < capacity; uTile += 32 )
				{
					int uEnd = b3MinInt( u1All, uTile + 31 );
					int uLen = uEnd - uTile + 1;
					uint32_t mask[32];
					if ( !b3VoxelFillFaceTileMask( data, wAxis, wSign, uAxis, vAxis, w, uTile, uLen, vTile, vLen, mask ) )
					{
						continue;
					}

					for ( int dv = 0; dv < vLen && planeCount < capacity; ++dv )
					{
						while ( mask[dv] != 0u && planeCount < capacity )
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

							float u0 = b3VoxVecAxisQ( data->origin, uAxis ) + (float)( uTile + du0 ) * h;
							float u1 = b3VoxVecAxisQ( data->origin, uAxis ) + (float)( uTile + du0 + runLen ) * h;
							float v0 = b3VoxVecAxisQ( data->origin, vAxis ) + (float)( vTile + dv ) * h;
							float v1 = b3VoxVecAxisQ( data->origin, vAxis ) + (float)( vTile + dv1 ) * h;

							float rMaxY = ( wAxis == 1 ) ? planeCoord : ( ( uAxis == 1 ) ? u1 : v1 );
							if ( rMaxY < minY - 1.0e-4f )
							{
								continue;
							}

							b3Vec3 segPt, boxPt;
							float dist = b3VoxSegmentToRect( mover->center1, mover->center2, wAxis, uAxis, vAxis, planeCoord,
															 u0, u1, v0, v1, &segPt, &boxPt );
							if ( dist > radius )
							{
								continue;
							}

							b3Vec3 delta;
							b3Vec3 normal;
							float offset;
							if ( dist <= 1.0e-6f )
							{
								normal = b3_voxelFaceNormals[d];
								delta = b3Vec3_zero;
								float d1 = b3Dot( mover->center1, normal );
								float d2 = b3Dot( mover->center2, normal );
								float pen = b3Dot( boxPt, normal ) - b3MinFloat( d1, d2 );
								offset = radius + b3MaxFloat( 0.0f, pen );
							}
							else
							{
								delta = b3Sub( segPt, boxPt );
								normal = b3MulSV( 1.0f / dist, delta );
								offset = radius - dist;
							}

							int hitC[3];
							hitC[wAxis] = w;
							hitC[uAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxisQ( boxPt, uAxis ) - b3VoxVecAxisQ( data->origin, uAxis ) ) * invH ),
													  uTile + du0, uTile + du0 + runLen - 1 );
							hitC[vAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxisQ( boxPt, vAxis ) - b3VoxVecAxisQ( data->origin, vAxis ) ) * invH ),
													  vTile + dv, vTile + dv1 - 1 );

							int sVec[3] = { 0, 0, 0 };
							sVec[wAxis] = wSign;
							if ( b3VoxVecAxisQ( delta, uAxis ) > 1.0e-5f ) sVec[uAxis] = 1;
							else if ( b3VoxVecAxisQ( delta, uAxis ) < -1.0e-5f ) sVec[uAxis] = -1;
							if ( b3VoxVecAxisQ( delta, vAxis ) > 1.0e-5f ) sVec[vAxis] = 1;
							else if ( b3VoxVecAxisQ( delta, vAxis ) < -1.0e-5f ) sVec[vAxis] = -1;

							if ( sVec[uAxis] != 0 || sVec[vAxis] != 0 )
							{
								uint8_t fmask = b3VoxelCellExposedMaskFast( data, hitC[0], hitC[1], hitC[2] );
								if ( !b3VoxelVoronoiActive( data, hitC[0], hitC[1], hitC[2], fmask, sVec[0], sVec[1], sVec[2] ) )
								{
									continue;
								}
							}

							int faceCode = ( sVec[uAxis] == 0 && sVec[vAxis] == 0 ) ? d : b3_voxelFaceConvexEdge;
							b3Plane plane = { normal, offset };
							bool dup = false;
							for ( int pi = 0; pi < planeCount; ++pi )
							{
								if ( b3Dot( planes[pi].plane.normal, normal ) > 0.999f &&
									 b3AbsFloat( planes[pi].plane.offset - plane.offset ) <= 1.0e-4f )
								{
									dup = true;
									break;
								}
							}
							if ( dup )
							{
								continue;
							}
							int dIdx = b3VoxelDirIndex( data, hitC[0] >> 3, hitC[1] >> 3, hitC[2] >> 3 );
							planes[planeCount++] = (b3PlaneResult){
								.plane = plane,
								.point = boxPt,
								.triangleIndex = b3PackVoxelHit( data, hitC[0], hitC[1], hitC[2], faceCode ),
								.childIndex = 0,
								.materialIndex = (int)b3VoxelGetBrickMaterial( data, dIdx ),
							};
						}
					}
				}
			}
		}
	}

	return planeCount;
}

b3TOIOutput b3VoxelTimeOfImpact( const b3VoxelData* data, const b3Shape* shapeB, const b3Sweep* sweepA, const b3Sweep* sweepB,
								 float maxFraction )
{
	b3TOIOutput best = { 0 };
	best.fraction = maxFraction;
	if ( data == NULL || data->solidCellCount <= 0 )
	{
		return best;
	}

	b3Transform xfA = {
		.p = b3Sub( sweepA->c1, b3RotateVector( sweepA->q1, sweepA->localCenter ) ),
		.q = sweepA->q1,
	};
	b3Transform xfA2 = {
		.p = b3Sub( sweepA->c2, b3RotateVector( sweepA->q2, sweepA->localCenter ) ),
		.q = sweepA->q2,
	};
	b3Transform invXfA = b3InvertTransform( xfA );
	b3Transform invXfA2 = b3InvertTransform( xfA2 );

	b3AABB worldBounds = b3ComputeSweptShapeAABB( shapeB, sweepB, maxFraction );
	b3AABB localBounds = b3AABB_Union( b3AABB_Transform( invXfA, worldBounds ), b3AABB_Transform( invXfA2, worldBounds ) );
	if ( !b3AABB_Overlaps( localBounds, data->tightLocalAABB ) )
	{
		return best;
	}

	b3Vec3 localCentroidB = b3GetShapeCentroid( shapeB );
	float minExtent = b3ComputeShapeMinExtent( shapeB, localCentroidB );
	float fallbackRadius = b3MaxFloat( 0.5f * minExtent, B3_LINEAR_SLOP );

	b3Transform xfB1 = {
		.p = b3Sub( sweepB->c1, b3RotateVector( sweepB->q1, sweepB->localCenter ) ),
		.q = sweepB->q1,
	};
	b3Transform xfB2 = {
		.p = b3Sub( sweepB->c2, b3RotateVector( sweepB->q2, sweepB->localCenter ) ),
		.q = sweepB->q2,
	};
	b3Vec3 c1A = b3InvTransformPoint( xfA, b3TransformPoint( xfB1, localCentroidB ) );
	b3Vec3 c2A = b3InvTransformPoint( xfA2, b3TransformPoint( xfB2, localCentroidB ) );
	b3Vec3 cap1StartA = b3Vec3_zero, cap1EndA = b3Vec3_zero;
	b3Vec3 cap2StartA = b3Vec3_zero, cap2EndA = b3Vec3_zero;
	bool isCapsule = ( shapeB->type == b3_capsuleShape );
	if ( isCapsule )
	{
		cap1StartA = b3InvTransformPoint( xfA, b3TransformPoint( xfB1, shapeB->capsule.center1 ) );
		cap1EndA = b3InvTransformPoint( xfA2, b3TransformPoint( xfB2, shapeB->capsule.center1 ) );
		cap2StartA = b3InvTransformPoint( xfA, b3TransformPoint( xfB1, shapeB->capsule.center2 ) );
		cap2EndA = b3InvTransformPoint( xfA2, b3TransformPoint( xfB2, shapeB->capsule.center2 ) );
	}

	b3TOIInput input = { 0 };
	input.sweepA = *sweepA;
	input.sweepB = *sweepB;
	input.proxyB = b3MakeShapeProxy( shapeB );
	input.maxFraction = maxFraction;

	float h = data->cellSize;
	float invH = data->invCellSize;
	int lo[3] = {
		b3MaxInt( 0, (int)floorf( ( localBounds.lowerBound.x - data->origin.x ) * invH ) ),
		b3MaxInt( 0, (int)floorf( ( localBounds.lowerBound.y - data->origin.y ) * invH ) ),
		b3MaxInt( 0, (int)floorf( ( localBounds.lowerBound.z - data->origin.z ) * invH ) ),
	};
	int hi[3] = {
		b3MinInt( data->cellCountX - 1, (int)floorf( ( localBounds.upperBound.x - data->origin.x ) * invH ) ),
		b3MinInt( data->cellCountY - 1, (int)floorf( ( localBounds.upperBound.y - data->origin.y ) * invH ) ),
		b3MinInt( data->cellCountZ - 1, (int)floorf( ( localBounds.upperBound.z - data->origin.z ) * invH ) ),
	};
	if ( lo[0] > hi[0] || lo[1] > hi[1] || lo[2] > hi[2] )
	{
		return best;
	}

	// Coalesce exposed faces into zero-thickness 4-corner quads so sliding fast bodies never snag
	// on internal cell or chunk-seam edges during continuous collision.
	for ( int d = 0; d < 6; ++d )
	{
		int wAxis = d >> 1;
		int wSign = ( ( d & 1 ) == 0 ) ? 1 : -1;
		int uAxis = ( wAxis == 0 ) ? 1 : 0;
		int vAxis = ( wAxis == 2 ) ? 1 : 2;
		float c1w = b3VoxVecAxisQ( c1A, wAxis );
		float c2w = b3VoxVecAxisQ( c2A, wAxis );
		float maxW = b3MaxFloat( c1w * (float)wSign, c2w * (float)wSign );
		if ( isCapsule )
		{
			float eMax = b3MaxFloat(
				b3MaxFloat( b3VoxVecAxisQ( cap1StartA, wAxis ) * (float)wSign,
							b3VoxVecAxisQ( cap1EndA, wAxis ) * (float)wSign ),
				b3MaxFloat( b3VoxVecAxisQ( cap2StartA, wAxis ) * (float)wSign,
							b3VoxVecAxisQ( cap2EndA, wAxis ) * (float)wSign ) );
			maxW = b3MaxFloat( maxW, eMax );
		}

		for ( int w = lo[wAxis]; w <= hi[wAxis]; ++w )
		{
			float planeCoord = b3VoxVecAxisQ( data->origin, wAxis ) + (float)( w + ( wSign > 0 ? 1 : 0 ) ) * h;
			// Skip back-facing slices where the body starts and ends behind the exposed face.
			if ( maxW < planeCoord * (float)wSign )
			{
				continue;
			}

			for ( int vTile = lo[vAxis]; vTile <= hi[vAxis]; vTile += 32 )
			{
				int vEnd = b3MinInt( hi[vAxis], vTile + 31 );
				int vLen = vEnd - vTile + 1;
				for ( int uTile = lo[uAxis]; uTile <= hi[uAxis]; uTile += 32 )
				{
					int uEnd = b3MinInt( hi[uAxis], uTile + 31 );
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

							float u0 = b3VoxVecAxisQ( data->origin, uAxis ) + (float)( uTile + du0 ) * h;
							float u1 = b3VoxVecAxisQ( data->origin, uAxis ) + (float)( uTile + du0 + runLen ) * h;
							float v0 = b3VoxVecAxisQ( data->origin, vAxis ) + (float)( vTile + dv ) * h;
							float v1 = b3VoxVecAxisQ( data->origin, vAxis ) + (float)( vTile + dv1 ) * h;

							b3Vec3 quad[4] = { b3Vec3_zero, b3Vec3_zero, b3Vec3_zero, b3Vec3_zero };
							b3VoxSetVecAxisQ( &quad[0], wAxis, planeCoord ); b3VoxSetVecAxisQ( &quad[0], uAxis, u0 ); b3VoxSetVecAxisQ( &quad[0], vAxis, v0 );
							b3VoxSetVecAxisQ( &quad[1], wAxis, planeCoord ); b3VoxSetVecAxisQ( &quad[1], uAxis, u1 ); b3VoxSetVecAxisQ( &quad[1], vAxis, v0 );
							b3VoxSetVecAxisQ( &quad[2], wAxis, planeCoord ); b3VoxSetVecAxisQ( &quad[2], uAxis, u1 ); b3VoxSetVecAxisQ( &quad[2], vAxis, v1 );
							b3VoxSetVecAxisQ( &quad[3], wAxis, planeCoord ); b3VoxSetVecAxisQ( &quad[3], uAxis, u0 ); b3VoxSetVecAxisQ( &quad[3], vAxis, v1 );

							input.proxyA = (b3ShapeProxy){ quad, 4, 0.0f };
							input.proxyB = b3MakeShapeProxy( shapeB );
							b3TOIOutput out = b3TimeOfImpact( &input );

							if ( 0.0f < out.fraction && out.fraction < input.maxFraction )
							{
								// Reject phantom TOI hits against flat continuation edges (chunk/tile seams)
								// via the 1-cell halo so fast sliders never snag across adjacent chunks.
								b3Quat qAt = b3NLerp( sweepA->q1, sweepA->q2, out.fraction );
								b3Transform xfAt = {
									.p = b3Sub( b3Lerp( sweepA->c1, sweepA->c2, out.fraction ),
												b3RotateVector( qAt, sweepA->localCenter ) ),
									.q = qAt,
								};
								b3Vec3 lp = b3InvTransformPoint( xfAt, out.point );
								b3Vec3 ln = b3InvRotateVector( xfAt.q, out.normal );
								int uc0 = uTile + du0;
								int uc1 = uTile + du0 + runLen;
								int vc0 = vTile + dv;
								int vc1 = vTile + dv1;
								int hitC[3];
								hitC[wAxis] = w;
								hitC[uAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxisQ( lp, uAxis ) - b3VoxVecAxisQ( data->origin, uAxis ) ) * invH ), uc0, uc1 - 1 );
								hitC[vAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxisQ( lp, vAxis ) - b3VoxVecAxisQ( data->origin, vAxis ) ) * invH ), vc0, vc1 - 1 );
								int sVec[3] = { 0, 0, 0 };
								sVec[wAxis] = wSign;
								if ( b3VoxVecAxisQ( ln, uAxis ) > 1.0e-3f ) sVec[uAxis] = 1;
								else if ( b3VoxVecAxisQ( ln, uAxis ) < -1.0e-3f ) sVec[uAxis] = -1;
								if ( b3VoxVecAxisQ( ln, vAxis ) > 1.0e-3f ) sVec[vAxis] = 1;
								else if ( b3VoxVecAxisQ( ln, vAxis ) < -1.0e-3f ) sVec[vAxis] = -1;

								bool phantomSeam = false;
								uint8_t fmask = b3VoxelCellExposedMaskFast( data, hitC[0], hitC[1], hitC[2] );
								if ( !b3VoxelVoronoiActive( data, hitC[0], hitC[1], hitC[2], fmask, sVec[0], sVec[1], sVec[2] ) )
								{
									phantomSeam = true;
								}
								else if ( ( c2w - c1w ) * (float)wSign >= -1.0e-4f )
								{
									// Sliding parallel to face (not approaching plane): ignore seam edges whose neighbor continues flat.
									float lu = b3VoxVecAxisQ( lp, uAxis );
									float lv = b3VoxVecAxisQ( lp, vAxis );
									int nc[3] = { hitC[0], hitC[1], hitC[2] };
									int nfc[3] = { hitC[0], hitC[1], hitC[2] };
									nfc[wAxis] = w + wSign;
									if ( lu <= u0 + 1.0e-3f )
									{
										nc[uAxis] = uc0 - 1; nfc[uAxis] = uc0 - 1;
										if ( b3VoxelGetCellHalo( data, nc[0], nc[1], nc[2] ) && !b3VoxelGetCellHalo( data, nfc[0], nfc[1], nfc[2] ) ) phantomSeam = true;
									}
									if ( lu >= u1 - 1.0e-3f )
									{
										nc[uAxis] = uc1; nfc[uAxis] = uc1;
										if ( b3VoxelGetCellHalo( data, nc[0], nc[1], nc[2] ) && !b3VoxelGetCellHalo( data, nfc[0], nfc[1], nfc[2] ) ) phantomSeam = true;
									}
									if ( lv <= v0 + 1.0e-3f )
									{
										nc[uAxis] = hitC[uAxis]; nfc[uAxis] = hitC[uAxis];
										nc[vAxis] = vc0 - 1; nfc[vAxis] = vc0 - 1;
										if ( b3VoxelGetCellHalo( data, nc[0], nc[1], nc[2] ) && !b3VoxelGetCellHalo( data, nfc[0], nfc[1], nfc[2] ) ) phantomSeam = true;
									}
									if ( lv >= v1 - 1.0e-3f )
									{
										nc[uAxis] = hitC[uAxis]; nfc[uAxis] = hitC[uAxis];
										nc[vAxis] = vc1; nfc[vAxis] = vc1;
										if ( b3VoxelGetCellHalo( data, nc[0], nc[1], nc[2] ) && !b3VoxelGetCellHalo( data, nfc[0], nfc[1], nfc[2] ) ) phantomSeam = true;
									}
								}

								if ( !phantomSeam )
								{
									best = out;
									input.maxFraction = out.fraction;
								}
							}
							else if ( out.fraction == 0.0f )
							{
								// Inner-sphere fallback so fast weapons never tunnel 1-cell walls.
								// For capsules, probe both endpoints as well as centroid so a long
								// spear starting in tip touch still stops on its leading end.
								b3Vec3 probePts[3];
								b3Vec3 probeStartA[3] = { cap1StartA, c1A, cap2StartA };
								b3Vec3 probeEndA[3] = { cap1EndA, c2A, cap2EndA };
								int probeCount = 1;
								float probeRadius = fallbackRadius + B3_LINEAR_SLOP;
								if ( isCapsule )
								{
									probePts[0] = shapeB->capsule.center1;
									probePts[1] = localCentroidB;
									probePts[2] = shapeB->capsule.center2;
									probeCount = 3;
									probeRadius = b3MaxFloat( 0.5f * shapeB->capsule.radius, B3_LINEAR_SLOP );
								}
								else
								{
									probePts[0] = localCentroidB;
								}
								for ( int pi = 0; pi < probeCount; ++pi )
								{
									input.proxyB = (b3ShapeProxy){ &probePts[pi], 1, probeRadius };
									b3TOIOutput fbOut = b3TimeOfImpact( &input );
									if ( 0.0f < fbOut.fraction && fbOut.fraction < input.maxFraction )
									{
										b3Quat qAt = b3NLerp( sweepA->q1, sweepA->q2, fbOut.fraction );
										b3Transform xfAt = {
											.p = b3Sub( b3Lerp( sweepA->c1, sweepA->c2, fbOut.fraction ),
														b3RotateVector( qAt, sweepA->localCenter ) ),
											.q = qAt,
										};
										b3Vec3 lp = b3InvTransformPoint( xfAt, fbOut.point );
										b3Vec3 ln = b3InvRotateVector( xfAt.q, fbOut.normal );
										int hitC[3];
										hitC[wAxis] = w;
										hitC[uAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxisQ( lp, uAxis ) - b3VoxVecAxisQ( data->origin, uAxis ) ) * invH ),
																  uTile + du0, uTile + du0 + runLen - 1 );
										hitC[vAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxisQ( lp, vAxis ) - b3VoxVecAxisQ( data->origin, vAxis ) ) * invH ),
																  vTile + dv, vTile + dv1 - 1 );
										int sVec[3] = { 0, 0, 0 };
										sVec[wAxis] = wSign;
										if ( b3VoxVecAxisQ( ln, uAxis ) > 1.0e-3f ) sVec[uAxis] = 1;
										else if ( b3VoxVecAxisQ( ln, uAxis ) < -1.0e-3f ) sVec[uAxis] = -1;
										if ( b3VoxVecAxisQ( ln, vAxis ) > 1.0e-3f ) sVec[vAxis] = 1;
										else if ( b3VoxVecAxisQ( ln, vAxis ) < -1.0e-3f ) sVec[vAxis] = -1;
										uint8_t fmask = b3VoxelCellExposedMaskFast( data, hitC[0], hitC[1], hitC[2] );
										if ( b3VoxelVoronoiActive( data, hitC[0], hitC[1], hitC[2], fmask, sVec[0], sVec[1], sVec[2] ) )
										{
											best = fbOut;
											best.usedFallback = true;
											input.maxFraction = fbOut.fraction;
										}
									}
									else if ( fbOut.fraction == 0.0f && isCapsule )
									{
										// Thin capsules (r <= B3_LINEAR_SLOP) or tips starting within
										// 0.25 * B3_LINEAR_SLOP hit b3TimeOfImpact's target floor at t=0.
										// Run an exact zero-radius endpoint plane crossing against this quad.
										float d1 = ( b3VoxVecAxisQ( probeStartA[pi], wAxis ) - planeCoord ) * (float)wSign;
										float d2 = ( b3VoxVecAxisQ( probeEndA[pi], wAxis ) - planeCoord ) * (float)wSign;
										float rCap = shapeB->capsule.radius;
										bool skinStop = ( d1 > rCap + 1.0e-5f );
										float stopOffset = skinStop ? rCap : 0.0f;
										if ( d1 > stopOffset && d2 <= stopOffset && ( d1 - d2 ) > 1.0e-7f )
										{
											float tCross = ( d1 - stopOffset ) / ( d1 - d2 );
											if ( 0.0f < tCross && tCross < input.maxFraction )
											{
												b3Vec3 lp = b3Lerp( probeStartA[pi], probeEndA[pi], tCross );
												b3Vec3 pQuad = lp;
												b3VoxSetVecAxisQ( &pQuad, wAxis, planeCoord );
												float pu = b3VoxVecAxisQ( pQuad, uAxis );
												float pv = b3VoxVecAxisQ( pQuad, vAxis );
												if ( pu >= u0 && pu <= u1 && pv >= v0 && pv <= v1 )
												{
													int hitC[3];
													hitC[wAxis] = w;
													hitC[uAxis] = b3ClampInt( (int)floorf( ( pu - b3VoxVecAxisQ( data->origin, uAxis ) ) * invH ),
																			  uTile + du0, uTile + du0 + runLen - 1 );
													hitC[vAxis] = b3ClampInt( (int)floorf( ( pv - b3VoxVecAxisQ( data->origin, vAxis ) ) * invH ),
																			  vTile + dv, vTile + dv1 - 1 );
													int sVec[3] = { 0, 0, 0 };
													sVec[wAxis] = wSign;
													uint8_t fmask = b3VoxelCellExposedMaskFast( data, hitC[0], hitC[1], hitC[2] );
													if ( b3VoxelVoronoiActive( data, hitC[0], hitC[1], hitC[2], fmask, sVec[0], sVec[1], sVec[2] ) )
													{
														b3Quat qAt = b3NLerp( sweepA->q1, sweepA->q2, tCross );
														b3Transform xfAt = {
															.p = b3Sub( b3Lerp( sweepA->c1, sweepA->c2, tCross ),
																		b3RotateVector( qAt, sweepA->localCenter ) ),
															.q = qAt,
														};
														best = (b3TOIOutput){ 0 };
														best.state = b3_toiStateHit;
														best.fraction = tCross;
														best.point = b3TransformPoint( xfAt, pQuad );
														best.normal = b3RotateVector( xfAt.q, b3_voxelFaceNormals[d] );
														best.usedFallback = true;
														input.maxFraction = tCross;
													}
												}
											}
										}
									}
								}
							}
						}
					}
				}
			}
		}
	}

	return best;
}

static b3AABB b3VoxProxyAABBAt( const b3ShapeProxy* proxy, b3Transform xf )
{
	b3Vec3 p0 = b3TransformPoint( xf, proxy->points[0] );
	b3AABB box = { p0, p0 };
	for ( int i = 1; i < proxy->count; ++i )
	{
		b3Vec3 p = b3TransformPoint( xf, proxy->points[i] );
		box.lowerBound = b3Min( box.lowerBound, p );
		box.upperBound = b3Max( box.upperBound, p );
	}
	return box;
}

b3NonlinearCastOutput b3VoxelCastNonlinear( const b3VoxelData* dataA, const b3NonlinearMotion* motionA,
											const b3ShapeProxy* proxyB, const b3NonlinearMotion* motionB,
											float maxFraction, float targetDistance, bool stopAtPenetration )
{
	b3NonlinearCastOutput best = { 0 };
	best.triangleIndex = -1;
	if ( dataA == NULL || dataA->solidCellCount <= 0 || motionA == NULL || proxyB == NULL || proxyB->count <= 0 ||
		 proxyB->points == NULL || motionB == NULL || !b3IsValidFloat( maxFraction ) || !( maxFraction >= 0.0f ) ||
		 !b3IsValidFloat( targetDistance ) || targetDistance < 0.0f || !b3IsValidFloat( proxyB->radius ) ||
		 proxyB->radius < 0.0f || !b3IsValidVec3( motionA->start.p ) || !b3IsValidQuat( motionA->start.q ) ||
		 !b3IsValidVec3( motionA->localCenter ) || !b3IsValidVec3( motionA->linearVelocity ) ||
		 !b3IsValidVec3( motionA->angularVelocity ) || !b3IsValidVec3( motionB->start.p ) ||
		 !b3IsValidQuat( motionB->start.q ) || !b3IsValidVec3( motionB->localCenter ) ||
		 !b3IsValidVec3( motionB->linearVelocity ) || !b3IsValidVec3( motionB->angularVelocity ) )
	{
		return best;
	}
	for ( int i = 0; i < proxyB->count; ++i )
	{
		if ( !b3IsValidVec3( proxyB->points[i] ) )
		{
			return best;
		}
	}

	float extraR = targetDistance;
	float inflateR = proxyB->radius + extraR;

	b3Transform xfA0 = b3GetNonlinearTransform( motionA, 0.0f );
	b3Transform xfB0 = b3GetNonlinearTransform( motionB, 0.0f );
	b3Transform xfAmid = b3GetNonlinearTransform( motionA, 0.5f * maxFraction );
	b3Transform xfBmid = b3GetNonlinearTransform( motionB, 0.5f * maxFraction );
	b3Transform xfA1 = b3GetNonlinearTransform( motionA, maxFraction );
	b3Transform xfB1 = b3GetNonlinearTransform( motionB, maxFraction );

	b3Transform rel0 = b3InvMulTransforms( xfA0, xfB0 );
	b3Transform relMid = b3InvMulTransforms( xfAmid, xfBmid );
	b3Transform rel1 = b3InvMulTransforms( xfA1, xfB1 );

	// Union AABB at t=0, t=0.5*maxFraction, t=maxFraction plus centripetal, Coriolis, and
	// combined rotational bow terms so large arcs and rotating voxel bodies never cull mid-arc hits.
	b3AABB localSwept = b3AABB_Union( b3VoxProxyAABBAt( proxyB, rel0 ),
									  b3AABB_Union( b3VoxProxyAABBAt( proxyB, relMid ), b3VoxProxyAABBAt( proxyB, rel1 ) ) );

	float thetaA = b3Length( motionA->angularVelocity ) * maxFraction;
	float thetaB = b3Length( motionB->angularVelocity ) * maxFraction;
	float halfThetaA = 0.5f * thetaA;
	float halfThetaB = 0.5f * thetaB;
	float bowB = 0.0f;
	if ( thetaA + thetaB > 1.0e-5f )
	{
		float rMaxB2 = 0.0f;
		for ( int i = 0; i < proxyB->count; ++i )
		{
			float d2 = b3DistanceSquared( proxyB->points[i], motionB->localCenter );
			if ( d2 > rMaxB2 )
			{
				rMaxB2 = d2;
			}
		}
		float rMaxB = sqrtf( rMaxB2 );
		float halfSum = halfThetaA + halfThetaB;
		bowB = rMaxB * b3MinFloat( 0.125f * halfSum * halfSum, 2.0f );
	}
	float bowA = 0.0f;
	if ( thetaA > 1.0e-5f )
	{
		float rMaxA2 = 0.0f;
		b3Transform rels[3] = { rel0, relMid, rel1 };
		for ( int ti = 0; ti < 3; ++ti )
		{
			for ( int i = 0; i < proxyB->count; ++i )
			{
				b3Vec3 pInA = b3TransformPoint( rels[ti], proxyB->points[i] );
				float d2 = b3DistanceSquared( pInA, motionA->localCenter );
				if ( d2 > rMaxA2 )
				{
					rMaxA2 = d2;
				}
			}
		}
		float rMaxA = sqrtf( rMaxA2 );
		float vRelMag = b3Length( b3Sub( motionB->linearVelocity, motionA->linearVelocity ) );
		float centripetal = rMaxA * b3MinFloat( 0.125f * halfThetaA * halfThetaA, 2.0f );
		float coriolis = b3MinFloat( 0.125f * halfThetaA * vRelMag * maxFraction, 2.0f * vRelMag * maxFraction );
		bowA = centripetal + coriolis;
	}
	localSwept = b3AABB_Inflate( localSwept, bowA + bowB + inflateR + 1.0e-3f );

	bool hasSolid = false;
	bool hasCand = b3VoxelHasContactCandidateInBox( dataA, localSwept, &hasSolid );
	if ( !hasCand && !hasSolid )
	{
		return best;
	}

	if ( stopAtPenetration )
	{
		b3ShapeProxy inflatedProxy = { proxyB->points, proxyB->count, inflateR };
		int hitCell[3] = { 0, 0, 0 };
		b3Vec3 hitPt = b3Vec3_zero;
		// b3OverlapVoxelAt calls b3MakeLocalProxy, which expects A -> B (invert rel0 = B -> A).
		if ( b3OverlapVoxelAt( dataA, b3InvertTransform( rel0 ), &inflatedProxy, hitCell, &hitPt ) )
		{
			b3Vec3 worldPt = b3TransformPoint( xfA0, hitPt );
			b3Vec3 cA0 = b3TransformPoint( xfA0, motionA->localCenter );
			b3Vec3 cB0 = b3TransformPoint( xfB0, motionB->localCenter );
			b3Vec3 vPtA = b3Add( motionA->linearVelocity, b3Cross( motionA->angularVelocity, b3Sub( worldPt, cA0 ) ) );
			b3Vec3 vPtB = b3Add( motionB->linearVelocity, b3Cross( motionB->angularVelocity, b3Sub( worldPt, cB0 ) ) );
			b3Vec3 vRel = b3Sub( vPtA, vPtB );
			b3Vec3 nW = b3LengthSquared( vRel ) > 1.0e-10f ? b3Normalize( vRel ) : (b3Vec3){ 0.0f, 1.0f, 0.0f };
			best.pointA = worldPt;
			best.pointB = worldPt;
			best.localPointA = hitPt;
			best.localPointB = b3InvTransformPoint( rel0, hitPt );
			best.normalA = nW;
			best.normalB = b3Neg( nW );
			best.fraction = 0.0f;
			best.iterations = 1;
			best.triangleIndex = b3PackVoxelHit( dataA, hitCell[0], hitCell[1], hitCell[2], b3_voxelFaceCornerOrInterior );
			best.hit = true;
			return best;
		}
	}

	if ( !hasCand )
	{
		return best;
	}

	float h = dataA->cellSize;
	float invH = dataA->invCellSize;
	int lo[3] = {
		b3MaxInt( 0, (int)floorf( ( localSwept.lowerBound.x - dataA->origin.x ) * invH ) ),
		b3MaxInt( 0, (int)floorf( ( localSwept.lowerBound.y - dataA->origin.y ) * invH ) ),
		b3MaxInt( 0, (int)floorf( ( localSwept.lowerBound.z - dataA->origin.z ) * invH ) ),
	};
	int hi[3] = {
		b3MinInt( dataA->cellCountX - 1, (int)floorf( ( localSwept.upperBound.x - dataA->origin.x ) * invH ) ),
		b3MinInt( dataA->cellCountY - 1, (int)floorf( ( localSwept.upperBound.y - dataA->origin.y ) * invH ) ),
		b3MinInt( dataA->cellCountZ - 1, (int)floorf( ( localSwept.upperBound.z - dataA->origin.z ) * invH ) ),
	};
	if ( lo[0] > hi[0] || lo[1] > hi[1] || lo[2] > hi[2] )
	{
		return best;
	}

	uint64_t activeSlices[6];
	if ( !b3VoxelActiveFaceSlices( dataA, lo, hi, activeSlices ) )
	{
		return best;
	}

	float curMax = maxFraction;
	b3NonlinearPrecomp precomp;
	b3InitNonlinearPrecomp( &precomp, motionA, proxyB, motionB );

	// Relative displacement direction for flat parallel-slide seam rejection and face order sorting.
	b3Vec3 relDisp = b3Sub( b3AABB_Center( b3VoxProxyAABBAt( proxyB, rel1 ) ),
							b3AABB_Center( b3VoxProxyAABBAt( proxyB, rel0 ) ) );

	// Sort cardinal directions to test incoming-facing quads first so curMax tightens immediately.
	int dirOrder[6] = { 0, 1, 2, 3, 4, 5 };
	float dirScore[6];
	for ( int i = 0; i < 6; ++i )
	{
		dirScore[i] = b3Dot( b3_voxelFaceNormals[i], relDisp );
	}
	for ( int i = 1; i < 6; ++i )
	{
		int kd = dirOrder[i];
		float ks = dirScore[i];
		int j = i - 1;
		while ( j >= 0 && dirScore[j] > ks )
		{
			dirOrder[j + 1] = dirOrder[j];
			dirScore[j + 1] = dirScore[j];
			--j;
		}
		dirOrder[j + 1] = kd;
		dirScore[j + 1] = ks;
	}

	for ( int di = 0; di < 6; ++di )
	{
		int d = dirOrder[di];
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
		bool useBits = ( w1 - w0 ) < 64;
		float maxBoundW = ( wSign > 0 ) ? b3VoxVecAxisQ( localSwept.upperBound, wAxis )
										: -b3VoxVecAxisQ( localSwept.lowerBound, wAxis );
		float loU = b3VoxVecAxisQ( localSwept.lowerBound, uAxis );
		float hiU = b3VoxVecAxisQ( localSwept.upperBound, uAxis );
		float loV = b3VoxVecAxisQ( localSwept.lowerBound, vAxis );
		float hiV = b3VoxVecAxisQ( localSwept.upperBound, vAxis );

		for ( int w = w0; w <= w1; ++w )
		{
			if ( useBits )
			{
				if ( wBits == 0ULL )
				{
					break;
				}
				int bit = (int)b3CTZ64( wBits );
				wBits &= wBits - 1ULL;
				w = w0 + bit;
				if ( w > w1 )
				{
					break;
				}
			}
			float planeCoord = b3VoxVecAxisQ( dataA->origin, wAxis ) + (float)( w + ( wSign > 0 ? 1 : 0 ) ) * h;
			if ( maxBoundW < planeCoord * (float)wSign )
			{
				continue;
			}

			for ( int vTile = lo[vAxis]; vTile <= hi[vAxis]; vTile += 32 )
			{
				int vEnd = b3MinInt( hi[vAxis], vTile + 31 );
				int vLen = vEnd - vTile + 1;
				for ( int uTile = lo[uAxis]; uTile <= hi[uAxis]; uTile += 32 )
				{
					int uEnd = b3MinInt( hi[uAxis], uTile + 31 );
					int uLen = uEnd - uTile + 1;
					uint32_t mask[32];
					if ( !b3VoxelFillFaceTileMask( dataA, wAxis, wSign, uAxis, vAxis, w, uTile, uLen, vTile, vLen, mask ) )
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

							float u0 = b3VoxVecAxisQ( dataA->origin, uAxis ) + (float)( uTile + du0 ) * h;
							float u1 = b3VoxVecAxisQ( dataA->origin, uAxis ) + (float)( uTile + du0 + runLen ) * h;
							float v0 = b3VoxVecAxisQ( dataA->origin, vAxis ) + (float)( vTile + dv ) * h;
							float v1 = b3VoxVecAxisQ( dataA->origin, vAxis ) + (float)( vTile + dv1 ) * h;
							if ( u1 < loU || u0 > hiU || v1 < loV || v0 > hiV )
							{
								continue;
							}

							b3Vec3 quad[4] = { b3Vec3_zero, b3Vec3_zero, b3Vec3_zero, b3Vec3_zero };
							b3VoxSetVecAxisQ( &quad[0], wAxis, planeCoord ); b3VoxSetVecAxisQ( &quad[0], uAxis, u0 ); b3VoxSetVecAxisQ( &quad[0], vAxis, v0 );
							b3VoxSetVecAxisQ( &quad[1], wAxis, planeCoord ); b3VoxSetVecAxisQ( &quad[1], uAxis, u1 ); b3VoxSetVecAxisQ( &quad[1], vAxis, v0 );
							b3VoxSetVecAxisQ( &quad[2], wAxis, planeCoord ); b3VoxSetVecAxisQ( &quad[2], uAxis, u1 ); b3VoxSetVecAxisQ( &quad[2], vAxis, v1 );
							b3VoxSetVecAxisQ( &quad[3], wAxis, planeCoord ); b3VoxSetVecAxisQ( &quad[3], uAxis, u0 ); b3VoxSetVecAxisQ( &quad[3], vAxis, v1 );

							b3NonlinearCastOutput out = b3ShapeCastNonlinearQuadPrecomp(
								&precomp, quad, proxyB, curMax, extraR, stopAtPenetration, b3_voxelFaceNormals[d] );
							if ( !out.hit || ( best.hit && out.fraction >= curMax ) )
							{
								continue;
							}

							b3Transform xfAt = b3GetNonlinearTransform( motionA, out.fraction );
							b3Vec3 lp = out.localPointA;
							b3Vec3 ln = b3InvRotateVector( xfAt.q, out.normalA );
							if ( out.fraction > 0.0f && b3Dot( ln, b3_voxelFaceNormals[d] ) <= 0.0f )
							{
								continue;
							}
							int uc0 = uTile + du0;
							int uc1 = uTile + du0 + runLen;
							int vc0 = vTile + dv;
							int vc1 = vTile + dv1;
							int hitC[3];
							hitC[wAxis] = w;
							hitC[uAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxisQ( lp, uAxis ) - b3VoxVecAxisQ( dataA->origin, uAxis ) ) * invH ), uc0, uc1 - 1 );
							hitC[vAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxisQ( lp, vAxis ) - b3VoxVecAxisQ( dataA->origin, vAxis ) ) * invH ), vc0, vc1 - 1 );

							int sVec[3] = { 0, 0, 0 };
							sVec[wAxis] = wSign;
							if ( b3VoxVecAxisQ( ln, uAxis ) > 1.0e-3f ) sVec[uAxis] = 1;
							else if ( b3VoxVecAxisQ( ln, uAxis ) < -1.0e-3f ) sVec[uAxis] = -1;
							if ( b3VoxVecAxisQ( ln, vAxis ) > 1.0e-3f ) sVec[vAxis] = 1;
							else if ( b3VoxVecAxisQ( ln, vAxis ) < -1.0e-3f ) sVec[vAxis] = -1;

							uint8_t fmask = b3VoxelCellExposedMaskFast( dataA, hitC[0], hitC[1], hitC[2] );
							if ( !b3VoxelVoronoiActive( dataA, hitC[0], hitC[1], hitC[2], fmask, sVec[0], sVec[1], sVec[2] ) )
							{
								continue;
							}

							bool phantomSeam = false;
							if ( out.fraction > 0.0f && b3VoxVecAxisQ( relDisp, wAxis ) * (float)wSign >= -1.0e-4f &&
								 ( thetaA + thetaB ) <= 1.0e-3f )
							{
								float lu = b3VoxVecAxisQ( lp, uAxis );
								float lv = b3VoxVecAxisQ( lp, vAxis );
								int nc[3] = { hitC[0], hitC[1], hitC[2] };
								int nfc[3] = { hitC[0], hitC[1], hitC[2] };
								nfc[wAxis] = w + wSign;
								if ( lu <= u0 + 1.0e-3f )
								{
									nc[uAxis] = uc0 - 1; nfc[uAxis] = uc0 - 1;
									if ( b3VoxelGetCellHalo( dataA, nc[0], nc[1], nc[2] ) && !b3VoxelGetCellHalo( dataA, nfc[0], nfc[1], nfc[2] ) ) phantomSeam = true;
								}
								if ( lu >= u1 - 1.0e-3f )
								{
									nc[uAxis] = uc1; nfc[uAxis] = uc1;
									if ( b3VoxelGetCellHalo( dataA, nc[0], nc[1], nc[2] ) && !b3VoxelGetCellHalo( dataA, nfc[0], nfc[1], nfc[2] ) ) phantomSeam = true;
								}
								if ( lv <= v0 + 1.0e-3f )
								{
									nc[uAxis] = hitC[uAxis]; nfc[uAxis] = hitC[uAxis];
									nc[vAxis] = vc0 - 1; nfc[vAxis] = vc0 - 1;
									if ( b3VoxelGetCellHalo( dataA, nc[0], nc[1], nc[2] ) && !b3VoxelGetCellHalo( dataA, nfc[0], nfc[1], nfc[2] ) ) phantomSeam = true;
								}
								if ( lv >= v1 - 1.0e-3f )
								{
									nc[uAxis] = hitC[uAxis]; nfc[uAxis] = hitC[uAxis];
									nc[vAxis] = vc1; nfc[vAxis] = vc1;
									if ( b3VoxelGetCellHalo( dataA, nc[0], nc[1], nc[2] ) && !b3VoxelGetCellHalo( dataA, nfc[0], nfc[1], nfc[2] ) ) phantomSeam = true;
								}
							}
							if ( phantomSeam )
							{
								continue;
							}

							int faceCode = ( sVec[uAxis] == 0 && sVec[vAxis] == 0 ) ? d : b3_voxelFaceConvexEdge;
							best = out;
							best.triangleIndex = b3PackVoxelHit( dataA, hitC[0], hitC[1], hitC[2], faceCode );
							curMax = out.fraction;
							if ( curMax == 0.0f )
							{
								return best;
							}
						}
					}
				}
			}
		}
	}

	return best;
}
