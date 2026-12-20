// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "voxel.h"
#include "voxel_internal.h"

#include "contact.h"
#include "ctz.h"
#include "manifold.h"
#include "math_internal.h"
#include "simd.h"

#include "box3d/constants.h"
#include "box3d/math_functions.h"

#include <float.h>
#include <math.h>
#include <string.h>

typedef struct b3VoxBoxFaceTable
{
	uint8_t axis;
	int8_t sign;
	uint8_t he[4];
	int8_t corners[4][3];
} b3VoxBoxFaceTable;

// Exact match to s_boxHull in hull.c (faces 0:-X, 1:+X, 2:-Y, 3:+Y, 4:-Z, 5:+Z).
static const b3VoxBoxFaceTable s_voxBoxFaces[6] = {
	// Face 0 (-X): origins 2(-,-,+), 1(-,+,+), 5(-,+,-), 6(-,-,-)
	{ 0, -1, { 0, 2, 4, 6 }, { { -1, -1, 1 }, { -1, 1, 1 }, { -1, 1, -1 }, { -1, -1, -1 } } },
	// Face 1 (+X): origins 0(+,+,+), 3(+,-,+), 7(+,-,-), 4(+,+,-)
	{ 0, 1, { 8, 10, 12, 14 }, { { 1, 1, 1 }, { 1, -1, 1 }, { 1, -1, -1 }, { 1, 1, -1 } } },
	// Face 2 (-Y): origins 3(+,-,+), 2(-,-,+), 6(-,-,-), 7(+,-,-)
	{ 1, -1, { 16, 7, 18, 11 }, { { 1, -1, 1 }, { -1, -1, 1 }, { -1, -1, -1 }, { 1, -1, -1 } } },
	// Face 3 (+Y): origins 1(-,+,+), 0(+,+,+), 4(+,+,-), 5(-,+,-)
	{ 1, 1, { 20, 15, 22, 3 }, { { -1, 1, 1 }, { 1, 1, 1 }, { 1, 1, -1 }, { -1, 1, -1 } } },
	// Face 4 (-Z): origins 7(+,-,-), 6(-,-,-), 5(-,+,-), 4(+,+,-)
	{ 2, -1, { 19, 5, 23, 13 }, { { 1, -1, -1 }, { -1, -1, -1 }, { -1, 1, -1 }, { 1, 1, -1 } } },
	// Face 5 (+Z): origins 0(+,+,+), 1(-,+,+), 2(-,-,+), 3(+,-,+).
	{ 2, 1, { 21, 1, 17, 9 }, { { 1, 1, 1 }, { -1, 1, 1 }, { -1, -1, 1 }, { 1, -1, 1 } } },
};

static inline uint8_t b3VoxBoxEdgeTag( int axis, int s1, int s2 )
{
	// Matches s_boxHull even half-edge ids: (s1, s2) in { (-,+), (-,-), (+,+), (+,-) }.
	int slot = ( s1 > 0 ? 2 : 0 ) | ( s2 < 0 ? 1 : 0 );
	if ( axis == 0 )
	{
		static const uint8_t tags[4] = { 16, 18, 20, 22 };
		return tags[slot];
	}
	if ( axis == 1 )
	{
		static const uint8_t tags[4] = { 0, 4, 8, 12 };
		return tags[slot];
	}
	if ( axis == 2 )
	{
		static const uint8_t tags[4] = { 2, 6, 14, 10 };
		return tags[slot];
	}
	return 0;
}

static inline b3Vec3 b3VoxBoxCorner( b3Vec3 center, const b3Vec3 axes[3], b3Vec3 half, const int8_t signs[3] )
{
	b3Vec3 p = center;
	p = b3MulAdd( p, (float)signs[0] * half.x, axes[0] );
	p = b3MulAdd( p, (float)signs[1] * half.y, axes[1] );
	p = b3MulAdd( p, (float)signs[2] * half.z, axes[2] );
	return p;
}

static inline float b3VoxBoxSupportRadius( const b3Vec3 axes[3], const float halfArr[3], b3Vec3 n )
{
	return b3AbsFloat( b3Dot( n, axes[0] ) ) * halfArr[0] + b3AbsFloat( b3Dot( n, axes[1] ) ) * halfArr[1] +
		   b3AbsFloat( b3Dot( n, axes[2] ) ) * halfArr[2];
}

// Strict check verifying an 8-vertex, 6-face, 24-edge b3HullData is an exact orthogonal cuboid.
bool b3IsOrthogonalBoxHull( const b3HullData* hullB, b3Vec3* outCenter, b3Vec3* outHalf, b3Matrix3* outRot )
{
	if ( hullB == NULL || hullB->vertexCount != 8 || hullB->faceCount != 6 || hullB->edgeCount != 24 )
	{
		return false;
	}

	const b3Plane* planes = b3GetHullPlanes( hullB );
	const b3Vec3* pts = b3GetHullPoints( hullB );
	if ( planes == NULL || pts == NULL )
	{
		return false;
	}

	bool used[6] = { false, false, false, false, false, false };
	b3Vec3 axes[3];
	float centerCoord[3];
	float halfCoord[3];

	for ( int k = 0; k < 3; ++k )
	{
		int first = -1;
		for ( int f = 0; f < 6; ++f )
		{
			if ( !used[f] )
			{
				first = f;
				break;
			}
		}
		if ( first < 0 )
		{
			return false;
		}
		used[first] = true;

		// Negate first plane normal so s_boxHull's (-X, +X, -Y, +Y, -Z, +Z) yields (+X, +Y, +Z).
		b3Vec3 n = b3Neg( planes[first].normal );
		float lenSq = b3Dot( n, n );
		if ( lenSq < 0.999998f || lenSq > 1.000002f )
		{
			return false;
		}
		for ( int prev = 0; prev < k; ++prev )
		{
			if ( b3AbsFloat( b3Dot( n, axes[prev] ) ) > 1.0e-5f )
			{
				return false;
			}
		}

		int opp = -1;
		for ( int f = 0; f < 6; ++f )
		{
			if ( !used[f] && b3Dot( n, planes[f].normal ) > 0.999999f )
			{
				opp = f;
				break;
			}
		}
		if ( opp < 0 )
		{
			return false;
		}
		used[opp] = true;

		float dPos = planes[opp].offset;
		float dNeg = planes[first].offset;
		float h = 0.5f * ( dPos + dNeg );
		if ( !b3IsValidFloat( h ) || h <= 0.0f )
		{
			return false;
		}
		axes[k] = n;
		centerCoord[k] = 0.5f * ( dPos - dNeg );
		halfCoord[k] = h;
	}

	if ( b3Dot( b3Cross( axes[0], axes[1] ), axes[2] ) < 0.0f )
	{
		axes[2] = b3Neg( axes[2] );
		centerCoord[2] = -centerCoord[2];
	}

	b3Vec3 center = b3Vec3_zero;
	center = b3MulAdd( center, centerCoord[0], axes[0] );
	center = b3MulAdd( center, centerCoord[1], axes[1] );
	center = b3MulAdd( center, centerCoord[2], axes[2] );

	float maxHalf = b3MaxFloat( halfCoord[0], b3MaxFloat( halfCoord[1], halfCoord[2] ) );
	float tol = 1.0e-4f * maxHalf;
	uint32_t seenCorners = 0u;

	for ( int i = 0; i < 8; ++i )
	{
		b3Vec3 rel = b3Sub( pts[i], center );
		uint32_t cornerBit = 0u;
		for ( int k = 0; k < 3; ++k )
		{
			float c = b3Dot( rel, axes[k] );
			if ( b3AbsFloat( b3AbsFloat( c ) - halfCoord[k] ) > tol )
			{
				return false;
			}
			if ( c >= 0.0f )
			{
				cornerBit |= 1u << k;
			}
		}
		seenCorners |= 1u << cornerBit;
	}
	if ( seenCorners != 0xFFu )
	{
		return false;
	}

	*outCenter = center;
	*outHalf = (b3Vec3){ halfCoord[0], halfCoord[1], halfCoord[2] };
	*outRot = (b3Matrix3){ axes[0], axes[1], axes[2] };
	return true;
}

// Analytical OBB-vs-rect narrowphase preserving exact b3VoxMakeFeatureId and 4-slab clip parity.
static void b3CollideBoxAndRect( b3VoxelCandList* out, const b3VoxelData* data, b3Vec3 centerInA, b3Matrix3 rot,
								 b3Vec3 half, b3AABB boxAABBInA, bool boxCenterSolid, int dirCode, int wAxis, int wSign,
								 int uAxis, int vAxis, int w, int u0, int u1, int v0, int v1, float wPlane,
								 float specDist, float linearSlop )
{
	float h = data->cellSize;
	float invH = data->invCellSize;
	float uMin = b3VoxVecAxis( data->origin, uAxis ) + (float)u0 * h;
	float uMax = b3VoxVecAxis( data->origin, uAxis ) + (float)u1 * h;
	float vMin = b3VoxVecAxis( data->origin, vAxis ) + (float)v0 * h;
	float vMax = b3VoxVecAxis( data->origin, vAxis ) + (float)v1 * h;
	float wBack = wPlane - (float)wSign * h;

	if ( b3VoxVecAxis( boxAABBInA.upperBound, uAxis ) < uMin - specDist ||
		 b3VoxVecAxis( boxAABBInA.lowerBound, uAxis ) > uMax + specDist ||
		 b3VoxVecAxis( boxAABBInA.upperBound, vAxis ) < vMin - specDist ||
		 b3VoxVecAxis( boxAABBInA.lowerBound, vAxis ) > vMax + specDist )
	{
		return;
	}

	float boxMinW =
		( wSign > 0 ) ? b3VoxVecAxis( boxAABBInA.lowerBound, wAxis ) : -b3VoxVecAxis( boxAABBInA.upperBound, wAxis );
	float boxMaxW =
		( wSign > 0 ) ? b3VoxVecAxis( boxAABBInA.upperBound, wAxis ) : -b3VoxVecAxis( boxAABBInA.lowerBound, wAxis );
	float signedPlane = (float)wSign * wPlane;
	float signedBack = (float)wSign * wBack;
	float faceSep = boxMinW - signedPlane;
	if ( faceSep > specDist || boxMaxW < signedBack - specDist )
	{
		return;
	}
	if ( !boxCenterSolid && boxMaxW < signedPlane )
	{
		return;
	}

	float origU = b3VoxVecAxis( data->origin, uAxis );
	float origV = b3VoxVecAxis( data->origin, vAxis );
	int hu0 = 0, hu1 = 0, hv0 = 0, hv1 = 0;
	bool haveRange = false;
	float edgeMargin = specDist + b3MaxFloat( 0.0f, -faceSep );
	uint8_t checkMask = 0u;
	if ( b3VoxVecAxis( boxAABBInA.lowerBound, uAxis ) < uMin + edgeMargin ) checkMask |= B3_RECT_EDGE_NEG_U;
	if ( b3VoxVecAxis( boxAABBInA.upperBound, uAxis ) > uMax - edgeMargin ) checkMask |= B3_RECT_EDGE_POS_U;
	if ( b3VoxVecAxis( boxAABBInA.lowerBound, vAxis ) < vMin + edgeMargin ) checkMask |= B3_RECT_EDGE_NEG_V;
	if ( b3VoxVecAxis( boxAABBInA.upperBound, vAxis ) > vMax - edgeMargin ) checkMask |= B3_RECT_EDGE_POS_V;
	uint8_t edgeMaskPacked = 0u;
	if ( checkMask != 0u )
	{
		hu0 = b3ClampInt( (int)floorf( ( b3VoxVecAxis( boxAABBInA.lowerBound, uAxis ) - specDist - origU ) * invH ), u0,
						  u1 - 1 );
		hu1 =
			b3ClampInt( (int)floorf( ( b3VoxVecAxis( boxAABBInA.upperBound, uAxis ) + specDist - origU ) * invH ) + 1,
						u0 + 1, u1 );
		hv0 = b3ClampInt( (int)floorf( ( b3VoxVecAxis( boxAABBInA.lowerBound, vAxis ) - specDist - origV ) * invH ), v0,
						  v1 - 1 );
		hv1 =
			b3ClampInt( (int)floorf( ( b3VoxVecAxis( boxAABBInA.upperBound, vAxis ) + specDist - origV ) * invH ) + 1,
						v0 + 1, v1 );
		haveRange = true;
		edgeMaskPacked = b3VoxComputeRectConvexEdges( data, wAxis, wSign, uAxis, vAxis, w, u0, u1, v0, v1, hu0, hu1, hv0,
													  hv1, checkMask );
	}
	uint8_t convexEdgeMask = edgeMaskPacked & 0x0Fu;
	uint8_t allConvexEdgeMask = edgeMaskPacked >> 4;
	b3Vec3 faceNormal = b3_voxelFaceNormals[dirCode];

	const b3Vec3 axes[3] = { rot.cx, rot.cy, rot.cz };
	const float halfArr[3] = { half.x, half.y, half.z };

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

	enum
	{
		AXIS_FACE_A,
		AXIS_FACE_B,
		AXIS_EDGE
	} bestKind = AXIS_FACE_A;
	float bestSep = faceSep;
	b3Vec3 bestNormal = faceNormal;
	int bestFaceB = -1;
	int bestEdgeA = -1;
	int bestEdgeAxisB = -1;
	int bestEdgeSign1 = 1;
	int bestEdgeSign2 = 1;
	bool yieldToOtherFace = false;

	if ( convexEdgeMask != 0u )
	{
		const float kTieTol = 0.005f * linearSlop;
		if ( allConvexEdgeMask & B3_RECT_EDGE_NEG_U )
		{
			float s = uMin - b3VoxVecAxis( boxAABBInA.upperBound, uAxis );
			if ( s > bestSep + kTieTol )
			{
				bestSep = s;
				yieldToOtherFace = true;
			}
		}
		if ( allConvexEdgeMask & B3_RECT_EDGE_POS_U )
		{
			float s = b3VoxVecAxis( boxAABBInA.lowerBound, uAxis ) - uMax;
			if ( s > bestSep + kTieTol )
			{
				bestSep = s;
				yieldToOtherFace = true;
			}
		}
		if ( allConvexEdgeMask & B3_RECT_EDGE_NEG_V )
		{
			float s = vMin - b3VoxVecAxis( boxAABBInA.upperBound, vAxis );
			if ( s > bestSep + kTieTol )
			{
				bestSep = s;
				yieldToOtherFace = true;
			}
		}
		if ( allConvexEdgeMask & B3_RECT_EDGE_POS_V )
		{
			float s = b3VoxVecAxis( boxAABBInA.lowerBound, vAxis ) - vMax;
			if ( s > bestSep + kTieTol )
			{
				bestSep = s;
				yieldToOtherFace = true;
			}
		}

		// Test all 6 box face normals in exact s_boxHull order (0:-X, 1:+X, 2:-Y, 3:+Y, 4:-Z, 5:+Z).
		for ( int f = 0; f < 6; ++f )
		{
			int fAxis = s_voxBoxFaces[f].axis;
			float fSign = (float)s_voxBoxFaces[f].sign;
			b3Vec3 n = b3MulSV( -fSign, axes[fAxis] );
			float slabMax = ( n.x >= 0.0f ? slab.upperBound.x : slab.lowerBound.x ) * n.x +
							( n.y >= 0.0f ? slab.upperBound.y : slab.lowerBound.y ) * n.y +
							( n.z >= 0.0f ? slab.upperBound.z : slab.lowerBound.z ) * n.z;
			float boxMin = b3Dot( n, centerInA ) - halfArr[fAxis];
			float sep = boxMin - slabMax;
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

		// Test edge-cross axes using the 3 unique box edge directions instead of 12 half-edges.
		int activeEdgeDirs = 0;
		if ( convexEdgeMask & ( B3_RECT_EDGE_NEG_V | B3_RECT_EDGE_POS_V ) ) activeEdgeDirs |= 1;
		if ( convexEdgeMask & ( B3_RECT_EDGE_NEG_U | B3_RECT_EDGE_POS_U ) ) activeEdgeDirs |= 2;

		for ( int ea = 0; ea < 2; ++ea )
		{
			if ( ( activeEdgeDirs & ( 1 << ea ) ) == 0 )
			{
				continue;
			}
			int eAxis = ( ea == 0 ) ? uAxis : vAxis;
			int oAxis = ( ea == 0 ) ? vAxis : uAxis;

			for ( int a = 0; a < 3; ++a )
			{
				int bAx = ( a == 0 ) ? 1 : 0;
				int cAx = ( a == 2 ) ? 1 : 2;
				float bw = b3VoxVecAxis( axes[a], wAxis );
				float bo = b3VoxVecAxis( axes[a], oAxis );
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

				// Match the supporting edge of the 4 parallel edges along axis a.
				int sb = ( b3Dot( n, axes[bAx] ) > 0.0f ) ? -1 : 1;
				int sc = ( b3Dot( n, axes[cAx] ) > 0.0f ) ? -1 : 1;
				b3Vec3 nb1 = b3MulSV( (float)sb, axes[bAx] );
				b3Vec3 nb2 = b3MulSV( (float)sc, axes[cAx] );
				if ( b3Dot( nb1, faceNormal ) >= 0.0f && b3Dot( nb2, faceNormal ) >= 0.0f )
				{
					continue;
				}
				float c1e = b3VoxVecAxis( nb1, eAxis );
				float c2e = b3VoxVecAxis( nb2, eAxis );
				if ( c1e * c2e > 0.0f )
				{
					continue;
				}

				float slabMax =
					( nw >= 0.0f ? sHi[wAxis] : sLo[wAxis] ) * nw + ( no >= 0.0f ? sHi[oAxis] : sLo[oAxis] ) * no;
				float boxMin = b3Dot( n, centerInA ) - b3VoxBoxSupportRadius( axes, halfArr, n );
				float sep = boxMin - slabMax;
				if ( sep > specDist )
				{
					return;
				}
				if ( sep > bestSep + 0.02f * linearSlop )
				{
					bestSep = sep;
					bestNormal = n;
					bestKind = AXIS_EDGE;
					bestEdgeA = ea;
					bestEdgeAxisB = a;
					bestEdgeSign1 = sb;
					bestEdgeSign2 = sc;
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
		float backSep = signedBack - boxMaxW;
		if ( backSep > bestSep + kTieTol )
		{
			if ( !haveRange )
			{
				hu0 = b3ClampInt(
					(int)floorf( ( b3VoxVecAxis( boxAABBInA.lowerBound, uAxis ) - specDist - origU ) * invH ), u0,
					u1 - 1 );
				hu1 = b3ClampInt(
					(int)floorf( ( b3VoxVecAxis( boxAABBInA.upperBound, uAxis ) + specDist - origU ) * invH ) + 1,
					u0 + 1, u1 );
				hv0 = b3ClampInt(
					(int)floorf( ( b3VoxVecAxis( boxAABBInA.lowerBound, vAxis ) - specDist - origV ) * invH ), v0,
					v1 - 1 );
				hv1 = b3ClampInt(
					(int)floorf( ( b3VoxVecAxis( boxAABBInA.upperBound, vAxis ) + specDist - origV ) * invH ) + 1,
					v0 + 1, v1 );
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

	b3VoxelClipVtx buf1[B3_MAX_CLIP_POINTS];
	b3VoxelClipVtx buf2[B3_MAX_CLIP_POINTS];

	if ( bestKind == AXIS_FACE_A )
	{
		// Analytical incident face selection: pick the box face whose normal minimizes dot(n, faceNormal).
		int incFace = 0;
		float minDotInc = FLT_MAX;
		for ( int f = 0; f < 6; ++f )
		{
			int fAxis = s_voxBoxFaces[f].axis;
			float d = (float)s_voxBoxFaces[f].sign * b3Dot( axes[fAxis], faceNormal );
			if ( d < minDotInc )
			{
				minDotInc = d;
				incFace = f;
			}
		}
		const b3VoxBoxFaceTable* ft = &s_voxBoxFaces[incFace];
		int count = 4;
		for ( int k = 0; k < 4; ++k )
		{
			int next = ( k + 1 ) & 3;
			buf1[k].pos = b3VoxBoxCorner( centerInA, axes, half, ft->corners[next] );
			buf1[k].pair = b3MakeFeaturePair( b3_featureShapeB, ft->he[k], b3_featureShapeB, ft->he[next] );
		}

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
			c[uAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxis( buf1[i].pos, uAxis ) - origU ) * invH ), u0, u1 - 1 );
			c[vAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxis( buf1[i].pos, vAxis ) - origV ) * invH ), v0, v1 - 1 );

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
		for ( int i = 0; i < 4; ++i )
		{
			b3Vec3 p = b3Vec3_zero;
			b3VoxSetVecAxis( &p, wAxis, wPlane );
			b3VoxSetVecAxis( &p, uAxis, ( i == 1 || i == 2 ) ? uMax : uMin );
			b3VoxSetVecAxis( &p, vAxis, ( i == 2 || i == 3 ) ? vMax : vMin );
			buf1[i].pos = p;
			buf1[i].pair = b3MakeFeaturePair( b3_featureShapeA, i, b3_featureShapeA, ( i + 1 ) & 3 );
		}
		int count = 4;

		const b3VoxBoxFaceTable* ft = &s_voxBoxFaces[bestFaceB];
		b3Vec3 refFaceN = b3MulSV( (float)ft->sign, axes[ft->axis] );
		b3Vec3 refOrigin = b3MulAdd( centerInA, halfArr[ft->axis], refFaceN );
		b3Plane refPlane = b3MakePlaneFromNormalAndPoint( refFaceN, refOrigin );

		const b3VoxelClipVtx* src = buf1;
		b3VoxelClipVtx* dst = buf2;
		for ( int k = 0; k < 4 && count > 0; ++k )
		{
			int next = ( k + 1 ) & 3;
			b3Vec3 vA = b3VoxBoxCorner( centerInA, axes, half, ft->corners[k] );
			b3Vec3 vB = b3VoxBoxCorner( centerInA, axes, half, ft->corners[next] );
			b3Vec3 sideN = b3Cross( b3Sub( vB, vA ), refFaceN );
			float sLenSq = b3Dot( sideN, sideN );
			if ( sLenSq > 1.0e-12f )
			{
				b3Plane clipP = b3MakePlaneFromNormalAndPoint( b3MulSV( 1.0f / sqrtf( sLenSq ), sideN ), vA );
				count = b3VoxClipPolyPlane( dst, src, count, clipP, ft->he[k] );
				const b3VoxelClipVtx* tmp = src;
				src = dst;
				dst = (b3VoxelClipVtx*)tmp;
			}
		}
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
			if ( !b3VoxVerifyPointVoronoi( data, wAxis, wSign, uAxis, vAxis, w, u0, u1, v0, v1, src[i].pos,
										   bestNormal ) )
			{
				continue;
			}
			int c[3];
			c[wAxis] = w;
			c[uAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxis( src[i].pos, uAxis ) - origU ) * invH ), u0, u1 - 1 );
			c[vAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxis( src[i].pos, vAxis ) - origV ) * invH ), v0, v1 - 1 );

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

	if ( bestKind == AXIS_EDGE && bestEdgeA >= 0 && bestEdgeAxisB >= 0 )
	{
		b3Vec3 a0 = b3Vec3_zero, a1 = b3Vec3_zero;
		b3VoxSetVecAxis( &a0, wAxis, wPlane );
		b3VoxSetVecAxis( &a1, wAxis, wPlane );
		if ( bestEdgeA == 0 )
		{
			float vPick = b3VoxVecAxis( bestNormal, vAxis ) >= 0.0f ? vMax : vMin;
			b3VoxSetVecAxis( &a0, uAxis, uMin );
			b3VoxSetVecAxis( &a0, vAxis, vPick );
			b3VoxSetVecAxis( &a1, uAxis, uMax );
			b3VoxSetVecAxis( &a1, vAxis, vPick );
		}
		else
		{
			float uPick = b3VoxVecAxis( bestNormal, uAxis ) >= 0.0f ? uMax : uMin;
			b3VoxSetVecAxis( &a0, uAxis, uPick );
			b3VoxSetVecAxis( &a0, vAxis, vMin );
			b3VoxSetVecAxis( &a1, uAxis, uPick );
			b3VoxSetVecAxis( &a1, vAxis, vMax );
		}

		int incFace = 0;
		float minDotInc = FLT_MAX;
		for ( int f = 0; f < 6; ++f )
		{
			int fAxis = s_voxBoxFaces[f].axis;
			float d = (float)s_voxBoxFaces[f].sign * b3Dot( axes[fAxis], bestNormal );
			if ( d < minDotInc )
			{
				minDotInc = d;
				incFace = f;
			}
		}

		if ( minDotInc < -0.90f )
		{
			const b3VoxBoxFaceTable* ft = &s_voxBoxFaces[incFace];
			b3Vec3 incN = b3MulSV( (float)ft->sign, axes[ft->axis] );
			b3Vec3 incOrigin = b3MulAdd( centerInA, halfArr[ft->axis], incN );
			b3Vec3 prismN = b3Neg( bestNormal );
			float t0 = 0.0f, t1 = 1.0f;
			int feat0 = 0xFE, feat1 = 0xFF;
			bool clippedOut = false;

			for ( int k = 0; k < 4; ++k )
			{
				int next = ( k + 1 ) & 3;
				b3Vec3 vA = b3VoxBoxCorner( centerInA, axes, half, ft->corners[k] );
				b3Vec3 vB = b3VoxBoxCorner( centerInA, axes, half, ft->corners[next] );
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
						if ( t > t0 )
						{
							t0 = t;
							feat0 = ft->he[k];
						}
					}
					else if ( d0 <= 0.0f && d1 > 0.0f )
					{
						float t = d0 / ( d0 - d1 );
						if ( t < t1 )
						{
							t1 = t;
							feat1 = ft->he[k];
						}
					}
					if ( t0 > t1 )
					{
						clippedOut = true;
						break;
					}
				}
			}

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
					if ( !b3VoxVerifyPointVoronoi( data, wAxis, wSign, uAxis, vAxis, w, u0, u1, v0, v1, pA,
												   bestNormal ) )
					{
						continue;
					}
					int c[3];
					c[wAxis] = w;
					c[uAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxis( pA, uAxis ) - origU ) * invH ), u0, u1 - 1 );
					c[vAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxis( pA, vAxis ) - origV ) * invH ), v0, v1 - 1 );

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

		int a = bestEdgeAxisB;
		int bAx = ( a == 0 ) ? 1 : 0;
		int cAx = ( a == 2 ) ? 1 : 2;
		b3Vec3 edgeMid = b3MulAdd( centerInA, (float)bestEdgeSign1 * halfArr[bAx], axes[bAx] );
		edgeMid = b3MulAdd( edgeMid, (float)bestEdgeSign2 * halfArr[cAx], axes[cAx] );
		b3Vec3 b0 = b3MulSub( edgeMid, halfArr[a], axes[a] );
		b3Vec3 b1 = b3MulAdd( edgeMid, halfArr[a], axes[a] );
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
		c[uAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxis( pA, uAxis ) - origU ) * invH ), u0, u1 - 1 );
		c[vAxis] = b3ClampInt( (int)floorf( ( b3VoxVecAxis( pA, vAxis ) - origV ) * invH ), v0, v1 - 1 );

		uint8_t edgeTag = b3VoxBoxEdgeTag( a, bestEdgeSign1, bestEdgeSign2 );
		b3VoxelCandManifold cand = { 0 };
		cand.normal = bestNormal;
		cand.pointCount = 1;
		cand.points[0].point = b3Lerp( pA, pB, 0.5f );
		cand.points[0].separation = b3Dot( b3Sub( pB, pA ), bestNormal );
		cand.points[0].pair = b3MakeFeaturePair( b3_featureShapeA, bestEdgeA & 0xFF, b3_featureShapeB, edgeTag );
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

void b3GatherVoxelBoxCandidates( b3VoxelCandList* out, const b3VoxelData* data, b3Vec3 centerInA, b3Matrix3 rot,
								 b3Vec3 half, float specDist, float linearSlop )
{
	b3Vec3 absExt = b3MulMV( b3AbsMatrix3( rot ), half );
	b3AABB boxAABB = { b3Sub( centerInA, absExt ), b3Add( centerInA, absExt ) };
	b3Vec3 sVec = { specDist, specDist, specDist };
	b3AABB qBox = { b3Sub( boxAABB.lowerBound, sVec ), b3Add( boxAABB.upperBound, sVec ) };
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

	int ccx = (int)floorf( ( centerInA.x - data->origin.x ) * invH );
	int ccy = (int)floorf( ( centerInA.y - data->origin.y ) * invH );
	int ccz = (int)floorf( ( centerInA.z - data->origin.z ) * invH );
	bool boxCenterSolid = b3VoxelGetCellHalo( data, ccx, ccy, ccz );

	uint64_t activeSlices[6];
	if ( !b3VoxelActiveFaceSlices( data, lo, hi, activeSlices ) )
	{
		return;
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

		float boxMinW = ( wSign > 0 ) ? b3VoxVecAxis( boxAABB.lowerBound, wAxis ) : -b3VoxVecAxis( boxAABB.upperBound, wAxis );
		float boxMaxW = ( wSign > 0 ) ? b3VoxVecAxis( boxAABB.upperBound, wAxis ) : -b3VoxVecAxis( boxAABB.lowerBound, wAxis );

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
			if ( boxMinW - signedPlane > specDist || boxMaxW < signedBack - specDist )
			{
				continue;
			}
			if ( !boxCenterSolid && boxMaxW < signedPlane )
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

							b3CollideBoxAndRect( out, data, centerInA, rot, half, boxAABB, boxCenterSolid, d, wAxis,
												 wSign, uAxis, vAxis, w, uTile + du0, uTile + du0 + runLen, vTile + dv,
												 vTile + dv1, wPlane, specDist, linearSlop );
						}
					}
				}
			}
		}
	}
}
