// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "voxel.h"
#include "voxel_internal.h"

#include "hull.h"
#include "math_internal.h"
#include "shape.h"

#include "box3d/collision.h"
#include "box3d/constants.h"
#include "box3d/math_functions.h"

#include <float.h>
#include <math.h>

b3Transform b3GetNonlinearTransform( const b3NonlinearMotion* motion, float t )
{
	if ( motion == NULL )
	{
		return b3Transform_identity;
	}
	b3Vec3 deltaAngle = b3MulSV( t, motion->angularVelocity );
	b3Quat dq = b3QuatFromExponentialMap( deltaAngle );
	b3Quat q = b3NormalizeQuat( b3MulQuat( dq, motion->start.q ) );
	b3Vec3 c0 = b3RotateVector( motion->start.q, motion->localCenter );
	b3Vec3 ct = b3RotateVector( q, motion->localCenter );
	b3Vec3 p = b3Add( b3MulAdd( motion->start.p, t, motion->linearVelocity ), b3Sub( c0, ct ) );
	return (b3Transform){ p, q };
}

static float b3ComputePerpRadius( const b3ShapeProxy* proxy, b3Vec3 localCenter, b3Quat startQ, b3Vec3 worldOmega,
								  float omegaMag )
{
	if ( omegaMag <= 1.0e-7f || proxy->count <= 0 )
	{
		return 0.0f;
	}
	b3Vec3 localOmegaHat = b3InvRotateVector( startQ, b3MulSV( 1.0f / omegaMag, worldOmega ) );
	float maxR2 = 0.0f;
	for ( int i = 0; i < proxy->count; ++i )
	{
		b3Vec3 r = b3Sub( proxy->points[i], localCenter );
		b3Vec3 c = b3Cross( r, localOmegaHat );
		float r2 = b3LengthSquared( c );
		if ( r2 > maxR2 )
		{
			maxR2 = r2;
		}
	}
	return sqrtf( maxR2 );
}

static b3Vec3 b3ProxyMeanPoint( const b3ShapeProxy* proxy )
{
	if ( proxy->count <= 0 )
	{
		return b3Vec3_zero;
	}
	b3Vec3 sum = b3Vec3_zero;
	for ( int i = 0; i < proxy->count; ++i )
	{
		sum = b3Add( sum, proxy->points[i] );
	}
	return b3MulSV( 1.0f / (float)proxy->count, sum );
}

static inline b3Transform b3EvalNonlinearFast( const b3NonlinearMotion* motion, float omegaMag, float t )
{
	if ( omegaMag <= 1.0e-7f || t == 0.0f )
	{
		return (b3Transform){ b3MulAdd( motion->start.p, t, motion->linearVelocity ), motion->start.q };
	}
	b3Quat dq = b3QuatFromExponentialMap( b3MulSV( t, motion->angularVelocity ) );
	b3Quat q = b3NormalizeQuat( b3MulQuat( dq, motion->start.q ) );
	b3Vec3 c0 = b3RotateVector( motion->start.q, motion->localCenter );
	b3Vec3 ct = b3RotateVector( q, motion->localCenter );
	b3Vec3 p = b3Add( b3MulAdd( motion->start.p, t, motion->linearVelocity ), b3Sub( c0, ct ) );
	return (b3Transform){ p, q };
}

void b3InitNonlinearPrecomp( b3NonlinearPrecomp* p, const b3NonlinearMotion* motionA, const b3ShapeProxy* proxyB,
							 const b3NonlinearMotion* motionB )
{
	p->origin = motionA->start.p;
	p->mA = *motionA;
	p->mB = *motionB;
	p->mA.start.p = b3Vec3_zero;
	p->mB.start.p = b3Sub( p->mB.start.p, p->origin );
	p->omegaA = b3Length( p->mA.angularVelocity );
	p->omegaB = b3Length( p->mB.angularVelocity );
	p->omegaSum = p->omegaA + p->omegaB;
	p->rPerpA = 0.0f;
	p->rPerpB = b3ComputePerpRadius( proxyB, p->mB.localCenter, p->mB.start.q, p->mB.angularVelocity, p->omegaB );
	p->cA0 = b3TransformPoint( p->mA.start, p->mA.localCenter );
	p->cB0 = b3TransformPoint( p->mB.start, p->mB.localCenter );
	p->xfA0 = p->mA.start;
	p->xfB0 = p->mB.start;
	p->meanB = b3ProxyMeanPoint( proxyB );
}

static b3NonlinearCastOutput b3ShapeCastNonlinearCore( const b3NonlinearPrecomp* p, const b3ShapeProxy* proxyA,
													   float rPerpA, const b3ShapeProxy* proxyB, float maxFraction,
													   float targetDistance, bool stopAtPenetration,
													   bool hasHintNormalA, b3Vec3 hintNormalA )
{
	b3NonlinearCastOutput out = { 0 };
	out.triangleIndex = -1;
	out.childIndex = 0;
	if ( proxyA->count <= 0 || proxyB->count <= 0 || maxFraction < 0.0f )
	{
		return out;
	}

	float totalRadius = proxyA->radius + proxyB->radius + b3MaxFloat( 0.0f, targetDistance );
	const float hitTol = 1.0e-4f;
	const int maxIter = 48;
	float t = 0.0f;
	float prevT = 0.0f;

	b3DistanceInput distIn = { 0 };
	distIn.proxyA = *proxyA;
	distIn.proxyB = *proxyB;
	distIn.useRadii = false;

	b3SimplexCache cache = { 0 };
	b3Vec3 lastNormalA = { 0.0f, 1.0f, 0.0f };

	for ( int iter = 0; iter < maxIter; ++iter )
	{
		float dtStep = t - prevT;
		if ( dtStep * p->omegaSum > 0.25f )
		{
			// Prevent stale simplex stalls when rotation flips the closest face.
			cache.count = 0;
		}
		prevT = t;

		b3Transform xfA = ( iter == 0 ) ? p->xfA0 : b3EvalNonlinearFast( &p->mA, p->omegaA, t );
		b3Transform xfB = ( iter == 0 ) ? p->xfB0 : b3EvalNonlinearFast( &p->mB, p->omegaB, t );
		distIn.transform = b3InvMulTransforms( xfA, xfB );

		b3DistanceOutput distOut = b3ShapeDistance( &distIn, &cache, NULL, 0 );
		float gap = distOut.distance - totalRadius;

		if ( gap <= hitTol )
		{
			b3Vec3 nA = lastNormalA;
			if ( distOut.distance > 1.0e-5f && b3LengthSquared( distOut.normal ) > 1.0e-12f )
			{
				nA = b3Normalize( b3RotateVector( xfA.q, distOut.normal ) );
			}
			else if ( iter == 0 && hasHintNormalA && b3LengthSquared( hintNormalA ) > 1.0e-12f )
			{
				nA = b3Normalize( b3RotateVector( xfA.q, hintNormalA ) );
			}
			else if ( iter == 0 )
			{
				b3Vec3 dCent = b3Sub( b3TransformPoint( xfB, p->meanB ),
									  b3TransformPoint( xfA, b3ProxyMeanPoint( proxyA ) ) );
				if ( b3LengthSquared( dCent ) > 1.0e-10f )
				{
					nA = b3Normalize( dCent );
				}
				else
				{
					b3Vec3 vRel = b3Sub( p->mA.linearVelocity, p->mB.linearVelocity );
					if ( b3LengthSquared( vRel ) > 1.0e-10f )
					{
						nA = b3Normalize( vRel );
					}
				}
			}

			b3Vec3 lpA = distOut.pointA;
			b3Vec3 lpB = b3InvTransformPoint( distIn.transform, distOut.pointB );
			b3Vec3 wA = b3MulAdd( b3TransformPoint( xfA, lpA ), proxyA->radius, nA );
			b3Vec3 wB = b3MulAdd( b3TransformPoint( xfA, distOut.pointB ), -proxyB->radius, nA );

			if ( iter == 0 && !stopAtPenetration )
			{
				b3Vec3 vPtA = b3Add( p->mA.linearVelocity, b3Cross( p->mA.angularVelocity, b3Sub( wA, p->cA0 ) ) );
				b3Vec3 vPtB = b3Add( p->mB.linearVelocity, b3Cross( p->mB.angularVelocity, b3Sub( wB, p->cB0 ) ) );
				// nA points A -> B: diving deeper requires (vPtB - vPtA) . nA < -1e-5.
				if ( b3Dot( b3Sub( vPtB, vPtA ), nA ) >= -1.0e-5f )
				{
					return out;
				}
			}

			out.pointA = b3Add( wA, p->origin );
			out.pointB = b3Add( wB, p->origin );
			out.localPointA = lpA;
			out.localPointB = lpB;
			out.normalA = nA;
			out.normalB = b3Neg( nA );
			out.fraction = t;
			out.iterations = iter + 1;
			out.hit = true;
			return out;
		}

		b3Vec3 nA = b3LengthSquared( distOut.normal ) > 1.0e-12f
						? b3Normalize( b3RotateVector( xfA.q, distOut.normal ) )
						: lastNormalA;
		lastNormalA = nA;

		float vLinClose = b3Dot( b3Sub( p->mA.linearVelocity, p->mB.linearVelocity ), nA );
		float vAngClose = ( rPerpA > 0.0f ? b3Length( b3Cross( nA, p->mA.angularVelocity ) ) * rPerpA : 0.0f ) +
						  ( p->rPerpB > 0.0f ? b3Length( b3Cross( nA, p->mB.angularVelocity ) ) * p->rPerpB : 0.0f );
		float vUpper = vLinClose + vAngClose;
		if ( vUpper <= 1.0e-7f )
		{
			return out;
		}

		t += gap / vUpper;
		if ( t > maxFraction )
		{
			return out;
		}
	}

	return out;
}

b3NonlinearCastOutput b3ShapeCastNonlinearQuadPrecomp( const b3NonlinearPrecomp* p, const b3Vec3 quad[4],
													  const b3ShapeProxy* proxyB, float maxFraction,
													  float targetDistance, bool stopAtPenetration,
													  b3Vec3 hintNormalA )
{
	b3ShapeProxy proxyA = { quad, 4, 0.0f };
	float rPerpA = p->omegaA > 1.0e-7f
					   ? b3ComputePerpRadius( &proxyA, p->mA.localCenter, p->mA.start.q, p->mA.angularVelocity, p->omegaA )
					   : 0.0f;
	return b3ShapeCastNonlinearCore( p, &proxyA, rPerpA, proxyB, maxFraction, targetDistance, stopAtPenetration,
									 true, hintNormalA );
}

b3NonlinearCastOutput b3ShapeCastNonlinearPair( const b3NonlinearCastPairInput* input )
{
	b3NonlinearCastOutput out = { 0 };
	out.triangleIndex = -1;
	if ( input == NULL || input->proxyA.count <= 0 || input->proxyB.count <= 0 ||
		 input->proxyA.points == NULL || input->proxyB.points == NULL || input->maxFraction < 0.0f )
	{
		return out;
	}
	b3NonlinearPrecomp p;
	b3InitNonlinearPrecomp( &p, &input->motionA, &input->proxyB, &input->motionB );
	float rPerpA = p.omegaA > 1.0e-7f
					   ? b3ComputePerpRadius( &input->proxyA, p.mA.localCenter, p.mA.start.q, p.mA.angularVelocity, p.omegaA )
					   : 0.0f;
	return b3ShapeCastNonlinearCore( &p, &input->proxyA, rPerpA, &input->proxyB, input->maxFraction,
									 input->targetDistance, input->stopAtPenetration, false, b3Vec3_zero );
}

static int b3ContactGeomRank( b3ContactGeomType t )
{
	switch ( t )
	{
		case b3_contactGeomSphere:
			return 0;
		case b3_contactGeomCapsule:
			return 1;
		case b3_contactGeomBox:
			return 2;
		case b3_contactGeomHull:
			return 3;
		case b3_contactGeomVoxel:
			return 4;
		default:
			return -1;
	}
}

static b3ShapeProxy b3ContactGeomToProxy( const b3ContactGeom* g, b3Vec3 boxPts[8] )
{
	b3ShapeProxy p = { 0 };
	switch ( g->type )
	{
		case b3_contactGeomSphere:
			boxPts[0] = g->sphere.center;
			p.points = boxPts;
			p.count = 1;
			p.radius = b3MaxFloat( g->sphere.radius, 0.0f );
			break;
		case b3_contactGeomCapsule:
			boxPts[0] = g->capsule.center1;
			boxPts[1] = g->capsule.center2;
			p.points = boxPts;
			p.count = 2;
			p.radius = b3MaxFloat( g->capsule.radius, 0.0f );
			break;
		case b3_contactGeomBox:
		{
			float hx = b3MaxFloat( g->boxHalf.x, 0.0f );
			float hy = b3MaxFloat( g->boxHalf.y, 0.0f );
			float hz = b3MaxFloat( g->boxHalf.z, 0.0f );
			boxPts[0] = (b3Vec3){ -hx, -hy, -hz };
			boxPts[1] = (b3Vec3){ hx, -hy, -hz };
			boxPts[2] = (b3Vec3){ -hx, hy, -hz };
			boxPts[3] = (b3Vec3){ hx, hy, -hz };
			boxPts[4] = (b3Vec3){ -hx, -hy, hz };
			boxPts[5] = (b3Vec3){ hx, -hy, hz };
			boxPts[6] = (b3Vec3){ -hx, hy, hz };
			boxPts[7] = (b3Vec3){ hx, hy, hz };
			p.points = boxPts;
			p.count = 8;
			p.radius = b3MaxFloat( g->boxRadius, 0.0f );
			break;
		}
		case b3_contactGeomHull:
			if ( g->hull != NULL )
			{
				p.points = b3GetHullPoints( g->hull );
				p.count = g->hull->vertexCount;
				p.radius = 0.0f;
			}
			break;
		default:
			break;
	}
	return p;
}

static b3BoxHull b3MakeClampedBoxHull( b3Vec3 half )
{
	return b3MakeBoxHull( b3MaxFloat( half.x, 1.0e-4f ), b3MaxFloat( half.y, 1.0e-4f ), b3MaxFloat( half.z, 1.0e-4f ) );
}

b3ShapeContactOutput b3ShapeContact( const b3ContactGeom* geomA, b3Transform transformA,
									 const b3ContactGeom* geomB, b3Transform transformB, float maxDistance )
{
	b3ShapeContactOutput out = { 0 };
	if ( geomA == NULL || geomB == NULL )
	{
		return out;
	}
	int rankA = b3ContactGeomRank( geomA->type );
	int rankB = b3ContactGeomRank( geomB->type );
	if ( rankA < 0 || rankB < 0 )
	{
		return out;
	}
	if ( geomA->type == b3_contactGeomHull && geomA->hull == NULL )
	{
		return out;
	}
	if ( geomB->type == b3_contactGeomHull && geomB->hull == NULL )
	{
		return out;
	}

	// Orient higher-rank geometry as reference A so dispatch covers each unordered pair once.
	bool swapped = ( rankB > rankA );
	const b3ContactGeom* refG = swapped ? geomB : geomA;
	const b3ContactGeom* incG = swapped ? geomA : geomB;
	b3Transform xfRef = swapped ? transformB : transformA;
	b3Transform xfInc = swapped ? transformA : transformB;
	b3Transform xfIncToRef = b3InvMulTransforms( xfRef, xfInc );

	// Voxel vs convex path (zero heap allocation via 16 KiB stack buffer inside b3CollideVoxelAndShape).
	if ( refG->type == b3_contactGeomVoxel )
	{
		if ( incG->type == b3_contactGeomVoxel || refG->voxel == NULL || refG->voxel->solidCellCount <= 0 )
		{
			return out;
		}
		b3Shape shapeInc = { 0 };
		b3BoxHull boxInc = { 0 };
		float extraInc = 0.0f;
		switch ( incG->type )
		{
			case b3_contactGeomSphere:
				shapeInc.type = b3_sphereShape;
				shapeInc.sphere = incG->sphere;
				break;
			case b3_contactGeomCapsule:
				shapeInc.type = b3_capsuleShape;
				shapeInc.capsule = incG->capsule;
				break;
			case b3_contactGeomBox:
				boxInc = b3MakeClampedBoxHull( incG->boxHalf );
				shapeInc.type = b3_hullShape;
				shapeInc.hull = &boxInc.base;
				extraInc = b3MaxFloat( incG->boxRadius, 0.0f );
				break;
			case b3_contactGeomHull:
				shapeInc.type = b3_hullShape;
				shapeInc.hull = incG->hull;
				break;
			default:
				return out;
		}
		b3Manifold ms[B3_MAX_MANIFOLDS];
		int mc = b3CollideVoxelAndShape( ms, B3_MAX_MANIFOLDS, refG->voxel, &shapeInc, xfIncToRef, true );
		bool found = false;
		float bestSep = FLT_MAX;
		b3Vec3 bestN = { 0.0f, 1.0f, 0.0f };
		b3Vec3 bestA = b3Vec3_zero;
		b3Vec3 bestB = b3Vec3_zero;
		for ( int mi = 0; mi < mc; ++mi )
		{
			for ( int pi = 0; pi < ms[mi].pointCount; ++pi )
			{
				const b3ManifoldPoint* mp = &ms[mi].points[pi];
				if ( mp->separation < bestSep )
				{
					found = true;
					bestSep = mp->separation;
					bestN = ms[mi].normal;
					bestA = mp->anchorA;
					bestB = mp->anchorB;
				}
			}
		}
		if ( !found )
		{
			return out;
		}
		float dist = bestSep - extraInc;
		if ( dist > maxDistance )
		{
			return out;
		}
		b3Vec3 pRefW = b3TransformPoint( xfRef, bestA );
		b3Vec3 pIncW = b3MulAdd( b3TransformPoint( xfRef, bestB ), -extraInc, b3RotateVector( xfRef.q, bestN ) );
		b3Vec3 nRefW = b3RotateVector( xfRef.q, bestN );
		if ( swapped )
		{
			out.pointA = pIncW;
			out.pointB = pRefW;
			out.normalA = b3Neg( nRefW );
		}
		else
		{
			out.pointA = pRefW;
			out.pointB = pIncW;
			out.normalA = nRefW;
		}
		out.distance = dist;
		out.hit = true;
		return out;
	}

	// Convex vs convex: exact GJK core distance first (handles all separated + rounded-border overlaps).
	b3Vec3 ptsRef[8];
	b3Vec3 ptsInc[8];
	b3ShapeProxy proxyRef = b3ContactGeomToProxy( refG, ptsRef );
	b3ShapeProxy proxyInc = b3ContactGeomToProxy( incG, ptsInc );
	if ( proxyRef.count <= 0 || proxyInc.count <= 0 )
	{
		return out;
	}

	b3DistanceInput distIn = { 0 };
	distIn.proxyA = proxyRef;
	distIn.proxyB = proxyInc;
	distIn.transform = xfIncToRef;
	distIn.useRadii = false;
	b3SimplexCache cache = { 0 };
	b3DistanceOutput distOut = b3ShapeDistance( &distIn, &cache, NULL, 0 );

	float totalR = proxyRef.radius + proxyInc.radius;
	float signedDist = distOut.distance - totalR;
	if ( signedDist > maxDistance )
	{
		return out;
	}

	if ( distOut.distance > 1.0e-5f && b3LengthSquared( distOut.normal ) > 1.0e-12f )
	{
		b3Vec3 nLoc = b3Normalize( distOut.normal );
		b3Vec3 pRefW = b3TransformPoint( xfRef, b3MulAdd( distOut.pointA, proxyRef.radius, nLoc ) );
		b3Vec3 pIncW = b3TransformPoint( xfRef, b3MulAdd( distOut.pointB, -proxyInc.radius, nLoc ) );
		b3Vec3 nRefW = b3RotateVector( xfRef.q, nLoc );
		if ( swapped )
		{
			out.pointA = pIncW;
			out.pointB = pRefW;
			out.normalA = b3Neg( nRefW );
		}
		else
		{
			out.pointA = pRefW;
			out.pointB = pIncW;
			out.normalA = nRefW;
		}
		out.distance = signedDist;
		out.hit = true;
		return out;
	}

	// Inner cores overlap: use Box3D's exact EPA-free deep-penetration manifold functions.
	b3LocalManifoldPoint mPts[B3_MAX_MANIFOLD_POINTS] = { 0 };
	b3LocalManifold lm = { .points = mPts };
	b3BoxHull boxRef = { 0 };
	b3BoxHull boxInc = { 0 };
	const b3HullData* hullRef = NULL;
	const b3HullData* hullInc = NULL;
	float extraRef = 0.0f;
	float extraInc = 0.0f;

	if ( refG->type == b3_contactGeomBox )
	{
		boxRef = b3MakeClampedBoxHull( refG->boxHalf );
		hullRef = &boxRef.base;
		extraRef = b3MaxFloat( refG->boxRadius, 0.0f );
	}
	else if ( refG->type == b3_contactGeomHull )
	{
		hullRef = refG->hull;
	}

	if ( incG->type == b3_contactGeomBox )
	{
		boxInc = b3MakeClampedBoxHull( incG->boxHalf );
		hullInc = &boxInc.base;
		extraInc = b3MaxFloat( incG->boxRadius, 0.0f );
	}
	else if ( incG->type == b3_contactGeomHull )
	{
		hullInc = incG->hull;
	}

	b3SimplexCache sCache = { 0 };
	b3SATCache satCache = { 0 };
	if ( hullRef != NULL )
	{
		if ( hullInc != NULL )
		{
			b3CollideHulls( &lm, B3_MAX_MANIFOLD_POINTS, hullRef, hullInc, xfIncToRef, &satCache );
		}
		else if ( incG->type == b3_contactGeomCapsule )
		{
			b3CollideHullAndCapsule( &lm, B3_MAX_MANIFOLD_POINTS, hullRef, &incG->capsule, xfIncToRef, &sCache );
		}
		else
		{
			b3CollideHullAndSphere( &lm, B3_MAX_MANIFOLD_POINTS, hullRef, &incG->sphere, xfIncToRef, &sCache );
		}
	}
	else if ( refG->type == b3_contactGeomCapsule )
	{
		if ( incG->type == b3_contactGeomCapsule )
		{
			b3CollideCapsules( &lm, B3_MAX_MANIFOLD_POINTS, &refG->capsule, &incG->capsule, xfIncToRef );
		}
		else
		{
			b3CollideCapsuleAndSphere( &lm, B3_MAX_MANIFOLD_POINTS, &refG->capsule, &incG->sphere, xfIncToRef );
		}
	}
	else
	{
		b3CollideSpheres( &lm, B3_MAX_MANIFOLD_POINTS, &refG->sphere, &incG->sphere, xfIncToRef );
	}

	if ( lm.pointCount <= 0 )
	{
		return out;
	}

	int bestIdx = 0;
	for ( int i = 1; i < lm.pointCount; ++i )
	{
		if ( lm.points[i].separation < lm.points[bestIdx].separation )
		{
			bestIdx = i;
		}
	}

	float bestSep = lm.points[bestIdx].separation;
	float dist = bestSep - ( extraRef + extraInc );
	if ( dist > maxDistance )
	{
		return out;
	}

	b3Vec3 nLoc = lm.normal;
	b3Vec3 mid = lm.points[bestIdx].point;
	b3Vec3 pRefLoc = b3MulAdd( mid, extraRef - 0.5f * bestSep, nLoc );
	b3Vec3 pIncLoc = b3MulAdd( mid, 0.5f * bestSep - extraInc, nLoc );
	b3Vec3 pRefW = b3TransformPoint( xfRef, pRefLoc );
	b3Vec3 pIncW = b3TransformPoint( xfRef, pIncLoc );
	b3Vec3 nRefW = b3RotateVector( xfRef.q, nLoc );
	if ( swapped )
	{
		out.pointA = pIncW;
		out.pointB = pRefW;
		out.normalA = b3Neg( nRefW );
	}
	else
	{
		out.pointA = pRefW;
		out.pointB = pIncW;
		out.normalA = nRefW;
	}
	out.distance = dist;
	out.hit = true;
	return out;
}
