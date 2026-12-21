// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#include "box3d/box3d.h"
#include "box3d/collision.h"
#include "box3d/constants.h"
#include "box3d/math_functions.h"
#include "contact.h"
#include "physics_world.h"
#include "recording.h"
#include "shape.h"
#include "voxel.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define VOX_CELL 0.1f
#define CHUNK_DIM 64
#define PIECE_DIM 16
#define PIECES_PER_AXIS ( CHUNK_DIM / PIECE_DIM )

static uint32_t BenchRand( uint32_t* s )
{
	uint32_t x = *s;
	x ^= x << 13;
	x ^= x >> 17;
	x ^= x << 5;
	*s = x;
	return x;
}

static float BenchRandF( uint32_t* s, float lo, float hi )
{
	return lo + ( hi - lo ) * ( (float)( BenchRand( s ) & 0x00FFFFFFu ) / (float)0x01000000u );
}

static int CmpDouble( const void* a, const void* b )
{
	double da = *(const double*)a;
	double db = *(const double*)b;
	return ( da > db ) - ( da < db );
}

// Simple deterministic dense 66^3 padded occupancy chunk for building both baseline 16^3 meshes
// and b3_voxelShape identically.
typedef struct DenseChunk
{
	uint8_t cells[66 * 66 * 66];
} DenseChunk;

static inline int DcIdx( int x, int y, int z )
{
	return ( ( z + 1 ) * 66 + ( y + 1 ) ) * 66 + ( x + 1 );
}

static inline uint8_t DcGet( const DenseChunk* c, int x, int y, int z )
{
	if ( x < -1 || x > 64 || y < -1 || y > 64 || z < -1 || z > 64 )
	{
		return 0u;
	}
	return c->cells[DcIdx( x, y, z )];
}

static inline void DcSet( DenseChunk* c, int x, int y, int z, uint8_t v )
{
	if ( x >= -1 && x <= 64 && y >= -1 && y <= 64 && z >= -1 && z <= 64 )
	{
		c->cells[DcIdx( x, y, z )] = v;
	}
}

static void FillFlatChunk( DenseChunk* c, int topY, bool haloXNeg, bool haloXPos )
{
	memset( c, 0, sizeof( *c ) );
	for ( int z = 0; z < 64; ++z )
	{
		for ( int y = 0; y < topY; ++y )
		{
			for ( int x = 0; x < 64; ++x )
			{
				DcSet( c, x, y, z, 1u );
			}
			if ( haloXNeg ) DcSet( c, -1, y, z, 1u );
			if ( haloXPos ) DcSet( c, 64, y, z, 1u );
		}
	}
}

static void FillSteppedChunk( DenseChunk* c )
{
	memset( c, 0, sizeof( *c ) );
	for ( int z = 0; z < 64; ++z )
	{
		for ( int x = 0; x < 64; ++x )
		{
			int h = 8 + ( ( x / 8 ) % 3 ) + ( ( z / 12 ) % 2 );
			for ( int y = 0; y < h; ++y )
			{
				DcSet( c, x, y, z, 1u );
			}
		}
	}
}

static void FillHillyChunk( DenseChunk* c, float phase )
{
	memset( c, 0, sizeof( *c ) );
	for ( int z = 0; z < 64; ++z )
	{
		for ( int x = 0; x < 64; ++x )
		{
			float fx = (float)x * 0.14f + phase;
			float fz = (float)z * 0.13f - phase * 0.7f;
			int h = 10 + (int)floorf( 4.0f * sinf( fx ) * cosf( fz ) + 2.5f * cosf( fx * 0.7f + fz * 1.1f ) );
			if ( h < 2 ) h = 2;
			if ( h > 24 ) h = 24;
			for ( int y = 0; y < h; ++y )
			{
				DcSet( c, x, y, z, 1u );
			}
		}
	}
}

static void FillBuriedChunk( DenseChunk* c )
{
	memset( c, 0, sizeof( *c ) );
	for ( int z = 0; z < 64; ++z )
		for ( int y = 0; y < 64; ++y )
			for ( int x = 0; x < 64; ++x )
				DcSet( c, x, y, z, 1u );
}

static void PushVoxelBox( b3VoxelBox** arr, int* count, int* cap, b3VoxelBox box )
{
	if ( *count == *cap )
	{
		int ncap = *cap > 0 ? *cap * 2 : 256;
		*arr = (b3VoxelBox*)realloc( *arr, (size_t)ncap * sizeof( b3VoxelBox ) );
		*cap = ncap;
	}
	( *arr )[( *count )++] = box;
}

static b3VoxelData* BuildVoxelFromDense( const DenseChunk* c )
{
	b3VoxelDef def = b3DefaultVoxelDef();
	def.cellSize = VOX_CELL;
	def.cellCountX = CHUNK_DIM;
	def.cellCountY = CHUNK_DIM;
	def.cellCountZ = CHUNK_DIM;
	b3VoxelData* v = b3CreateVoxelData( &def );

	b3VoxelBox* boxes = NULL;
	int count = 0;
	int cap = 0;

	// Bulk-pack 8x8x8 bricks / uniform runs into one b3VoxelData_FillBoxes call.
	for ( int bz = 0; bz < 8; ++bz )
	{
		for ( int by = 0; by < 8; ++by )
		{
			for ( int bx = 0; bx < 8; ++bx )
			{
				int sum = 0;
				for ( int lz = 0; lz < 8; ++lz )
					for ( int ly = 0; ly < 8; ++ly )
						for ( int lx = 0; lx < 8; ++lx )
							sum += DcGet( c, bx * 8 + lx, by * 8 + ly, bz * 8 + lz );
				if ( sum == 0 )
				{
					continue;
				}
				if ( sum == 512 )
				{
					PushVoxelBox( &boxes, &count, &cap,
								  (b3VoxelBox){ (int16_t)( bx * 8 ), (int16_t)( by * 8 ), (int16_t)( bz * 8 ),
												(int16_t)( bx * 8 + 8 ), (int16_t)( by * 8 + 8 ), (int16_t)( bz * 8 + 8 ), 1, 0 } );
					continue;
				}
				for ( int lz = 0; lz < 8; ++lz )
				{
					int z = bz * 8 + lz;
					for ( int lx = 0; lx < 8; ++lx )
					{
						int x = bx * 8 + lx;
						int y = by * 8;
						int yEnd = by * 8 + 8;
						while ( y < yEnd )
						{
							if ( !DcGet( c, x, y, z ) ) { ++y; continue; }
							int y0 = y;
							while ( y < yEnd && DcGet( c, x, y, z ) ) ++y;
							PushVoxelBox( &boxes, &count, &cap,
										  (b3VoxelBox){ (int16_t)x, (int16_t)y0, (int16_t)z,
														(int16_t)( x + 1 ), (int16_t)y, (int16_t)( z + 1 ), 1, 0 } );
						}
					}
				}
			}
		}
	}
	// Copy 1-cell cross-chunk halo slices if set.
	for ( int z = -1; z <= 64; ++z )
	{
		for ( int y = -1; y <= 64; ++y )
		{
			if ( DcGet( c, -1, y, z ) )
				PushVoxelBox( &boxes, &count, &cap, (b3VoxelBox){ -1, (int16_t)y, (int16_t)z, 0, (int16_t)( y + 1 ), (int16_t)( z + 1 ), 1, 0 } );
			if ( DcGet( c, 64, y, z ) )
				PushVoxelBox( &boxes, &count, &cap, (b3VoxelBox){ 64, (int16_t)y, (int16_t)z, 65, (int16_t)( y + 1 ), (int16_t)( z + 1 ), 1, 0 } );
		}
	}
	if ( count > 0 )
	{
		b3VoxelData_FillBoxes( v, boxes, count );
	}
	free( boxes );
	return v;
}

typedef struct MeshChunk
{
	b3BodyId bodies[64];
	b3ShapeId shapes[64];
	b3MeshData* meshes[64];
	int pieceCount;
} MeshChunk;

// Greedy-mesh one 16^3 sub-piece.
static b3MeshData* CookPiece16( const DenseChunk* c, int px, int py, int pz )
{
	int ox = px * PIECE_DIM;
	int oy = py * PIECE_DIM;
	int oz = pz * PIECE_DIM;

	int maxVerts = 16 * 16 * 8 * 4;
	int maxTris = 16 * 16 * 8 * 2;
	b3Vec3* verts = (b3Vec3*)malloc( (size_t)maxVerts * sizeof( b3Vec3 ) );
	int* tris = (int*)malloc( (size_t)maxTris * 3 * sizeof( int ) );
	int vCount = 0;
	int tCount = 0;

	for ( int d = 0; d < 6; ++d )
	{
		int wAxis = d >> 1;
		int wSign = ( ( d & 1 ) == 0 ) ? 1 : -1;
		int uAxis = ( wAxis == 0 ) ? 1 : 0;
		int vAxis = ( wAxis == 2 ) ? 1 : 2;
		int base[3] = { ox, oy, oz };

		for ( int w = 0; w < PIECE_DIM; ++w )
		{
			uint16_t mask[PIECE_DIM] = { 0 };
			bool any = false;
			for ( int v = 0; v < PIECE_DIM; ++v )
			{
				for ( int u = 0; u < PIECE_DIM; ++u )
				{
					int p[3];
					p[wAxis] = base[wAxis] + w;
					p[uAxis] = base[uAxis] + u;
					p[vAxis] = base[vAxis] + v;
					if ( !DcGet( c, p[0], p[1], p[2] ) ) continue;
					p[wAxis] += wSign;
					if ( !DcGet( c, p[0], p[1], p[2] ) )
					{
						mask[v] |= (uint16_t)( 1u << u );
						any = true;
					}
				}
			}
			if ( !any ) continue;

			for ( int v = 0; v < PIECE_DIM; ++v )
			{
				for ( int u = 0; u < PIECE_DIM; ++u )
				{
					if ( ( mask[v] & ( 1u << u ) ) == 0 ) continue;
					int uEnd = u + 1;
					while ( uEnd < PIECE_DIM && ( mask[v] & ( 1u << uEnd ) ) != 0 ) ++uEnd;
					uint16_t runMask = (uint16_t)( ( ( 1u << ( uEnd - u ) ) - 1u ) << u );
					int vEnd = v + 1;
					while ( vEnd < PIECE_DIM && ( mask[vEnd] & runMask ) == runMask )
					{
						mask[vEnd] &= (uint16_t)~runMask;
						++vEnd;
					}
					mask[v] &= (uint16_t)~runMask;

					// Build 4 corners in chunk-local coordinates (CCW outward winding).
					float wc = (float)( base[wAxis] + w + ( wSign > 0 ? 1 : 0 ) ) * VOX_CELL;
					float u0 = (float)( base[uAxis] + u ) * VOX_CELL;
					float u1 = (float)( base[uAxis] + uEnd ) * VOX_CELL;
					float v0 = (float)( base[vAxis] + v ) * VOX_CELL;
					float v1 = (float)( base[vAxis] + vEnd ) * VOX_CELL;

					b3Vec3 q[4] = { b3Vec3_zero, b3Vec3_zero, b3Vec3_zero, b3Vec3_zero };
					( &q[0].x )[wAxis] = wc; ( &q[0].x )[uAxis] = u0; ( &q[0].x )[vAxis] = v0;
					( &q[1].x )[wAxis] = wc; ( &q[1].x )[uAxis] = u1; ( &q[1].x )[vAxis] = v0;
					( &q[2].x )[wAxis] = wc; ( &q[2].x )[uAxis] = u1; ( &q[2].x )[vAxis] = v1;
					( &q[3].x )[wAxis] = wc; ( &q[3].x )[uAxis] = u0; ( &q[3].x )[vAxis] = v1;

					// Ensure CCW outward normal matches face direction.
					b3Vec3 e1 = b3Sub( q[1], q[0] );
					b3Vec3 e2 = b3Sub( q[2], q[0] );
					b3Vec3 n = b3Cross( e1, e2 );
					bool flip = ( ( &n.x )[wAxis] * (float)wSign ) < 0.0f;

					if ( vCount + 4 > maxVerts || tCount + 2 > maxTris )
					{
						break;
					}
					int vi = vCount;
					verts[vCount++] = q[0];
					verts[vCount++] = q[1];
					verts[vCount++] = q[2];
					verts[vCount++] = q[3];

					if ( flip )
					{
						tris[tCount * 3 + 0] = vi + 0;
						tris[tCount * 3 + 1] = vi + 2;
						tris[tCount * 3 + 2] = vi + 1;
						tris[( tCount + 1 ) * 3 + 0] = vi + 0;
						tris[( tCount + 1 ) * 3 + 1] = vi + 3;
						tris[( tCount + 1 ) * 3 + 2] = vi + 2;
					}
					else
					{
						tris[tCount * 3 + 0] = vi + 0;
						tris[tCount * 3 + 1] = vi + 1;
						tris[tCount * 3 + 2] = vi + 2;
						tris[( tCount + 1 ) * 3 + 0] = vi + 0;
						tris[( tCount + 1 ) * 3 + 1] = vi + 2;
						tris[( tCount + 1 ) * 3 + 2] = vi + 3;
					}
					tCount += 2;
				}
			}
		}
	}

	b3MeshData* mesh = NULL;
	if ( tCount > 0 )
	{
		b3MeshDef def = { 0 };
		def.vertices = verts;
		def.vertexCount = vCount;
		def.indices = tris;
		def.triangleCount = tCount;
		def.weldVertices = true;
		def.weldTolerance = 0.001f;
		def.identifyEdges = true;
		def.useMedianSplit = true;
		mesh = b3CreateMesh( &def, NULL, 0 );
	}

	free( verts );
	free( tris );
	return mesh;
}

static MeshChunk CreateMeshChunkInWorld( b3WorldId world, const DenseChunk* c, b3Pos origin, const b3ShapeDef* sd )
{
	MeshChunk mc = { 0 };
	for ( int pz = 0; pz < PIECES_PER_AXIS; ++pz )
	{
		for ( int py = 0; py < PIECES_PER_AXIS; ++py )
		{
			for ( int px = 0; px < PIECES_PER_AXIS; ++px )
			{
				b3MeshData* m = CookPiece16( c, px, py, pz );
				if ( m == NULL ) continue;
				int idx = mc.pieceCount++;
				mc.meshes[idx] = m;
				if ( world.index1 != 0 )
				{
					b3BodyDef bd = b3DefaultBodyDef();
					bd.type = b3_staticBody;
					bd.position = origin;
					mc.bodies[idx] = b3CreateBody( world, &bd );
					mc.shapes[idx] = b3CreateMeshShape( mc.bodies[idx], sd, m, b3Vec3_one );
				}
			}
		}
	}
	return mc;
}

static void DestroyMeshChunk( MeshChunk* mc )
{
	for ( int i = 0; i < mc->pieceCount; ++i )
	{
		b3DestroyMesh( mc->meshes[i] );
		mc->meshes[i] = NULL;
	}
	mc->pieceCount = 0;
}

static void Bench1_RestingPiles( void )
{
	DenseChunk* flat = (DenseChunk*)malloc( sizeof( DenseChunk ) );
	DenseChunk* stepped = (DenseChunk*)malloc( sizeof( DenseChunk ) );
	FillFlatChunk( flat, 8, false, false );
	FillSteppedChunk( stepped );
	for ( int z = 0; z < 64; ++z )
	{
		for ( int x = 0; x < 64; ++x )
		{
			if ( x < 2 || x >= 62 || z < 2 || z >= 62 )
			{
				for ( int y = 8; y < 18; ++y )
				{
					DcSet( flat, x, y, z, 1u );
					DcSet( stepped, x, y, z, 1u );
				}
			}
		}
	}

	double stepMs[2] = { 0 };
	int awakeOut[2] = { 0 };
	const DenseChunk* floors[2] = { flat, stepped };

	for ( int mode = 0; mode < 2; ++mode )
	{
		for ( int fi = 0; fi < 2; ++fi )
		{
			b3WorldDef wd = b3DefaultWorldDef();
			wd.gravity = (b3Vec3){ 0.0f, -9.81f, 0.0f };
			b3WorldId w = b3CreateWorld( &wd );
			b3ShapeDef sd = b3DefaultShapeDef();
			sd.baseMaterial.friction = 0.6f;

			MeshChunk mc = { 0 };
			if ( mode == 0 )
			{
				mc = CreateMeshChunkInWorld( w, floors[fi], b3Pos_zero, &sd );
			}
			else
			{
				b3VoxelData* v = BuildVoxelFromDense( floors[fi] );
				b3BodyDef sb = b3DefaultBodyDef();
				b3BodyId g = b3CreateBody( w, &sb );
				b3CreateVoxelShape( g, &sd, v );
				b3DestroyVoxelData( v );
			}

			b3BoxHull box = b3MakeBoxHull( 0.16f, 0.16f, 0.16f );
			b3ShapeDef bsd = b3DefaultShapeDef();
			bsd.density = 1.0f;
			bsd.baseMaterial.friction = 0.6f;
			uint32_t rng = 0x11112222u ^ (uint32_t)( fi * 0x9E37u );
			b3BodyId bodies[200];
			float yBase = fi == 0 ? 1.1f : 1.7f;
			for ( int i = 0; i < 200; ++i )
			{
				int gx = i % 10;
				int gz = ( i / 10 ) % 10;
				int gy = i / 100;
				b3BodyDef db = b3DefaultBodyDef();
				db.type = b3_dynamicBody;
				db.position = (b3Pos){ 1.4 + gx * 0.40 + BenchRandF( &rng, -0.02f, 0.02f ),
									   yBase + gy * 0.46,
									   1.4 + gz * 0.40 + BenchRandF( &rng, -0.02f, 0.02f ) };
				db.rotation = b3MakeQuatFromAxisAngle( b3Normalize( (b3Vec3){ 0.2f, 1.0f, 0.1f } ), BenchRandF( &rng, -0.7f, 0.7f ) );
				bodies[i] = b3CreateBody( w, &db );
				b3CreateHullShape( bodies[i], &bsd, &box.base );
			}

			uint64_t t0 = b3GetTicks();
			for ( int step = 0; step < 3600; ++step )
			{
				b3World_Step( w, 1.0f / 60.0f, 4 );
			}
			stepMs[mode] += (double)b3GetMilliseconds( t0 );
			for ( int i = 0; i < 200; ++i )
			{
				if ( b3Body_IsAwake( bodies[i] ) ) awakeOut[mode]++;
			}
			b3DestroyWorld( w );
			DestroyMeshChunk( &mc );
		}
	}

	free( flat );
	free( stepped );
	printf( "| 1. Resting 400-box piles (flat+stepped, 3600 steps) | %.1f ms (awake=%d) | %.1f ms (awake=%d) | %.2fx faster | gate: 0 awake & >=1.25x |\n",
			stepMs[0], awakeOut[0], stepMs[1], awakeOut[1], stepMs[0] / ( stepMs[1] > 1e-6 ? stepMs[1] : 1e-6 ) );
}

static void Bench2_SeamSliding( void )
{
	DenseChunk* left = (DenseChunk*)malloc( sizeof( DenseChunk ) );
	DenseChunk* right = (DenseChunk*)malloc( sizeof( DenseChunk ) );
	FillFlatChunk( left, 8, false, true );
	FillFlatChunk( right, 8, true, false );

	const float speeds[3] = { 2.0f, 8.0f, 20.0f };
	float maxVy[2] = { 0.0f, 0.0f };

	for ( int mode = 0; mode < 2; ++mode )
	{
		for ( int sk = 0; sk < 3; ++sk )
		{
			for ( int si = 0; si < 3; ++si )
			{
				b3WorldDef wd = b3DefaultWorldDef();
				wd.gravity = (b3Vec3){ 0.0f, -9.81f, 0.0f };
				b3WorldId w = b3CreateWorld( &wd );
				b3ShapeDef sd = b3DefaultShapeDef();
				sd.baseMaterial.friction = 0.0f;
				sd.baseMaterial.restitution = 0.0f;

				MeshChunk mcl = { 0 }, mcr = { 0 };
				if ( mode == 0 )
				{
					mcl = CreateMeshChunkInWorld( w, left, b3Pos_zero, &sd );
					mcr = CreateMeshChunkInWorld( w, right, (b3Pos){ 6.4, 0.0, 0.0 }, &sd );
				}
				else
				{
					b3VoxelData* vl = BuildVoxelFromDense( left );
					b3VoxelData* vr = BuildVoxelFromDense( right );
					b3BodyDef sb = b3DefaultBodyDef();
					b3BodyId bl = b3CreateBody( w, &sb );
					sb.position = (b3Pos){ 6.4, 0.0, 0.0 };
					b3BodyId br = b3CreateBody( w, &sb );
					b3CreateVoxelShape( bl, &sd, vl );
					b3CreateVoxelShape( br, &sd, vr );
					b3DestroyVoxelData( vl );
					b3DestroyVoxelData( vr );
				}

				b3BodyDef db = b3DefaultBodyDef();
				db.type = b3_dynamicBody;
				db.fixedRotation = true;
				db.position = (b3Pos){ 0.6, 1.05, 1.6 };
				b3BodyId b = b3CreateBody( w, &db );
				if ( sk == 0 )
				{
					b3BoxHull bx = b3MakeBoxHull( 0.25f, 0.25f, 0.25f );
					b3CreateHullShape( b, &sd, &bx.base );
				}
				else if ( sk == 1 )
				{
					b3Sphere sp = { b3Vec3_zero, 0.25f };
					b3CreateSphereShape( b, &sd, &sp );
				}
				else
				{
					b3Capsule cp = { { -0.2f, 0.0f, 0.0f }, { 0.2f, 0.0f, 0.0f }, 0.25f };
					b3CreateCapsuleShape( b, &sd, &cp );
				}
				for ( int i = 0; i < 10; ++i ) b3World_Step( w, 1.0f / 60.0f, 4 );
				b3Body_SetLinearVelocity( b, (b3Vec3){ speeds[si], 0.0f, 0.0f } );
				for ( int i = 0; i < 600; ++i )
				{
					b3World_Step( w, 1.0f / 60.0f, 4 );
					float vy = b3AbsFloat( b3Body_GetLinearVelocity( b ).y );
					if ( vy > maxVy[mode] ) maxVy[mode] = vy;
					if ( b3Body_GetPosition( b ).x > 11.5 ) break;
				}
				b3DestroyWorld( w );
				DestroyMeshChunk( &mcl );
				DestroyMeshChunk( &mcr );
			}
		}
	}
	free( left );
	free( right );
	printf( "| 2. Seam sliding (2/8/20 m/s, 3 shapes) | max|vy|=%.6f | max|vy|=%.6f | - | gate: 0.0000 |\n",
			maxVy[0], maxVy[1] );
}

static void Bench3_DynamicConvexRain( void )
{
	DenseChunk* hill = (DenseChunk*)malloc( sizeof( DenseChunk ) );
	FillHillyChunk( hill, 0.5f );
	b3HullData* complexHull = b3CreateComplexHull( 0.16f );

	double collideMs[2] = { 0 };
	int tunnels[2] = { 0 };
	for ( int mode = 0; mode < 2; ++mode )
	{
		b3WorldDef wd = b3DefaultWorldDef();
		wd.gravity = (b3Vec3){ 0.0f, -9.81f, 0.0f };
		b3WorldId w = b3CreateWorld( &wd );
		b3ShapeDef sd = b3DefaultShapeDef();
		MeshChunk mc = { 0 };
		if ( mode == 0 )
		{
			mc = CreateMeshChunkInWorld( w, hill, b3Pos_zero, &sd );
		}
		else
		{
			b3VoxelData* v = BuildVoxelFromDense( hill );
			b3BodyDef sb = b3DefaultBodyDef();
			b3BodyId g = b3CreateBody( w, &sb );
			b3CreateVoxelShape( g, &sd, v );
			b3DestroyVoxelData( v );
		}

		b3Sphere sp = { b3Vec3_zero, 0.14f };
		b3Capsule cp = { { 0.0f, -0.14f, 0.0f }, { 0.0f, 0.14f, 0.0f }, 0.1f };
		b3ShapeDef bsd = b3DefaultShapeDef();
		bsd.density = 1.0f;
		uint32_t rng = 0x33445566u;
		b3BodyId bodies[200];
		for ( int i = 0; i < 200; ++i )
		{
			b3BodyDef db = b3DefaultBodyDef();
			db.type = b3_dynamicBody;
			db.isBullet = ( i < 20 );
			db.position = (b3Pos){ BenchRandF( &rng, 0.8f, 5.6f ), 2.6 + ( i / 20 ) * 0.45, BenchRandF( &rng, 0.8f, 5.6f ) };
			if ( i < 20 )
			{
				db.linearVelocity = (b3Vec3){ 0.0f, -35.0f, 0.0f };
			}
			db.rotation = b3MakeQuatFromAxisAngle( b3Normalize( (b3Vec3){ BenchRandF( &rng, -1, 1 ), 1.0f, BenchRandF( &rng, -1, 1 ) } ),
												  BenchRandF( &rng, -1.5f, 1.5f ) );
			bodies[i] = b3CreateBody( w, &db );
			if ( i % 3 == 0 ) b3CreateSphereShape( bodies[i], &bsd, &sp );
			else if ( i % 3 == 1 ) b3CreateCapsuleShape( bodies[i], &bsd, &cp );
			else b3CreateHullShape( bodies[i], &bsd, complexHull );
		}

		for ( int step = 0; step < 300; ++step )
		{
			b3World_Step( w, 1.0f / 60.0f, 4 );
			collideMs[mode] += (double)b3World_GetProfile( w ).collide;
		}
		for ( int i = 0; i < 200; ++i )
		{
			b3Pos p = b3Body_GetPosition( bodies[i] );
			if ( p.y < 0.0 && p.x >= 0.2 && p.x <= 6.2 && p.z >= 0.2 && p.z <= 6.2 ) tunnels[mode]++;
		}
		b3DestroyWorld( w );
		DestroyMeshChunk( &mc );
	}
	b3DestroyHull( complexHull );
	free( hill );
	printf( "| 3. Dynamic convex rain (200 bodies) | collide=%.2f ms (tun=%d) | collide=%.2f ms (tun=%d) | %.2fx ratio | gate: <=0.70x & 0 tun |\n",
			collideMs[0], tunnels[0], collideMs[1], tunnels[1], collideMs[1] / ( collideMs[0] > 1e-6 ? collideMs[0] : 1e-6 ) );
}

typedef struct BenchMoverCtx
{
	b3CollisionPlane planes[256];
	int count;
	int totalEmitted;
} BenchMoverCtx;

static bool BenchMoverCb( b3ShapeId shapeId, const b3PlaneResult* results, int count, void* context )
{
	B3_UNUSED( shapeId );
	BenchMoverCtx* ctx = (BenchMoverCtx*)context;
	ctx->totalEmitted += count;
	for ( int i = 0; i < count && ctx->count < 256; ++i )
	{
		ctx->planes[ctx->count++] = (b3CollisionPlane){
			.plane = results[i].plane,
			.pushLimit = FLT_MAX,
			.push = 0.0f,
			.clipVelocity = true,
		};
	}
	return true;
}

static void Bench4_CapsuleMover( void )
{
	DenseChunk* hill = (DenseChunk*)malloc( sizeof( DenseChunk ) );
	FillHillyChunk( hill, 1.1f );
	double moverMs[2] = { 0 };
	int planeSum[2] = { 0 };

	for ( int mode = 0; mode < 2; ++mode )
	{
		b3WorldDef wd = b3DefaultWorldDef();
		b3WorldId w = b3CreateWorld( &wd );
		b3ShapeDef sd = b3DefaultShapeDef();
		MeshChunk mc = { 0 };
		if ( mode == 0 )
		{
			mc = CreateMeshChunkInWorld( w, hill, b3Pos_zero, &sd );
		}
		else
		{
			b3VoxelData* v = BuildVoxelFromDense( hill );
			b3BodyDef sb = b3DefaultBodyDef();
			b3BodyId g = b3CreateBody( w, &sb );
			b3CreateVoxelShape( g, &sd, v );
			b3DestroyVoxelData( v );
		}

		uint32_t rng = 0x55667788u;
		b3Pos pos[32];
		for ( int i = 0; i < 32; ++i )
		{
			pos[i] = (b3Pos){ BenchRandF( &rng, 1.0f, 5.4f ), 1.4, BenchRandF( &rng, 1.0f, 5.4f ) };
		}

		uint64_t t0 = b3GetTicks();
		for ( int step = 0; step < 120; ++step )
		{
			for ( int i = 0; i < 32; ++i )
			{
				b3Capsule cap = { { 0.0f, 0.3f, 0.0f }, { 0.0f, 1.3f, 0.0f }, 0.3f };
				BenchMoverCtx ctx = { 0 };
				b3World_CollideMoverAbove( w, pos[i], &cap, -0.1f, b3DefaultQueryFilter(), BenchMoverCb, &ctx );
				planeSum[mode] += ctx.totalEmitted;
				b3SolvePlanes( (b3Vec3){ 0.05f, -0.02f, 0.02f }, ctx.planes, ctx.count );
				b3World_CastMover( w, pos[i], &cap, (b3Vec3){ 0.0f, -0.5f, 0.0f }, b3DefaultQueryFilter(), NULL, NULL );
			}
		}
		moverMs[mode] = (double)b3GetMilliseconds( t0 );
		b3DestroyWorld( w );
		DestroyMeshChunk( &mc );
	}
	free( hill );
	printf( "| 4. 32 capsule movers (120 steps) | %.2f ms (planes=%d) | %.2f ms (planes=%d) | %.2fx ratio (%.1fx fewer) | gate: <=0.50x & >=4x fewer |\n",
			moverMs[0], planeSum[0], moverMs[1], planeSum[1],
			moverMs[1] / ( moverMs[0] > 1e-6 ? moverMs[0] : 1e-6 ),
			(double)planeSum[0] / ( planeSum[1] > 0 ? (double)planeSum[1] : 1.0 ) );
}

typedef struct RayAcceptZeroCtx
{
	float bestFraction;
	bool hit;
} RayAcceptZeroCtx;

static float RayAcceptZeroCb( b3ShapeId shapeId, b3Pos point, b3Vec3 normal, float fraction, uint64_t userMaterialId,
							  int triangleIndex, int childIndex, void* context )
{
	B3_UNUSED( shapeId, point, normal, userMaterialId, triangleIndex, childIndex );
	RayAcceptZeroCtx* ctx = (RayAcceptZeroCtx*)context;
	ctx->hit = true;
	if ( fraction < ctx->bestFraction )
	{
		ctx->bestFraction = fraction;
	}
	return fraction;
}

static void Bench5_RaycastBursts( void )
{
	DenseChunk* hill = (DenseChunk*)malloc( sizeof( DenseChunk ) );
	FillHillyChunk( hill, 0.3f );

	const int N = 10000;
	b3Pos* origins = (b3Pos*)malloc( (size_t)N * sizeof( b3Pos ) );
	b3Vec3* dirs = (b3Vec3*)malloc( (size_t)N * sizeof( b3Vec3 ) );
	uint32_t rng = 0x99AABBCCu;
	int interiorTotal = 0;
	for ( int i = 0; i < N; ++i )
	{
		if ( i < 1000 )
		{
			// Guaranteed interior rays inside solid rock.
			origins[i] = (b3Pos){ BenchRandF( &rng, 0.5f, 5.9f ), 0.15, BenchRandF( &rng, 0.5f, 5.9f ) };
			dirs[i] = (b3Vec3){ 5.0f, 0.0f, 0.0f };
			interiorTotal++;
		}
		else if ( i < 3000 )
		{
			// Grazing rays skimming terrain height.
			origins[i] = (b3Pos){ -2.0, 1.15 + BenchRandF( &rng, -0.3f, 0.3f ), BenchRandF( &rng, 0.5f, 5.9f ) };
			dirs[i] = (b3Vec3){ 30.0f, 0.0f, 0.0f };
		}
		else
		{
			// Mixed terrain/sky rays.
			origins[i] = (b3Pos){ BenchRandF( &rng, -3.0f, 9.0f ), BenchRandF( &rng, 1.5f, 8.0f ), BenchRandF( &rng, -3.0f, 9.0f ) };
			b3Vec3 d = b3Normalize( (b3Vec3){ BenchRandF( &rng, -1, 1 ), BenchRandF( &rng, -1.0f, 0.2f ), BenchRandF( &rng, -1, 1 ) } );
			dirs[i] = b3MulSV( 30.0f, d );
		}
	}

	double meanMs[2] = { 0 }, p99Ms[2] = { 0 };
	int intDet[2] = { 0 };
	double batchTimes[10];

	for ( int mode = 0; mode < 2; ++mode )
	{
		b3WorldDef wd = b3DefaultWorldDef();
		b3WorldId w = b3CreateWorld( &wd );
		b3ShapeDef sd = b3DefaultShapeDef();
		MeshChunk mc = { 0 };
		if ( mode == 0 )
		{
			mc = CreateMeshChunkInWorld( w, hill, b3Pos_zero, &sd );
		}
		else
		{
			b3VoxelData* v = BuildVoxelFromDense( hill );
			b3BodyDef sb = b3DefaultBodyDef();
			b3BodyId g = b3CreateBody( w, &sb );
			b3CreateVoxelShape( g, &sd, v );
			b3DestroyVoxelData( v );
		}

		for ( int rep = 0; rep < 10; ++rep )
		{
			uint64_t t0 = b3GetTicks();
			int detected = 0;
			for ( int i = 0; i < N; ++i )
			{
				RayAcceptZeroCtx rc = { 2.0f, false };
				b3World_CastRay( w, origins[i], dirs[i], b3DefaultQueryFilter(), RayAcceptZeroCb, &rc );
				if ( i < 1000 && rc.hit && rc.bestFraction == 0.0f ) detected++;
			}
			batchTimes[rep] = (double)b3GetMilliseconds( t0 );
			if ( rep == 0 ) intDet[mode] = detected;
		}
		double sum = 0.0;
		for ( int rep = 0; rep < 10; ++rep ) sum += batchTimes[rep];
		qsort( batchTimes, 10, sizeof( double ), CmpDouble );
		meanMs[mode] = sum / 10.0;
		p99Ms[mode] = batchTimes[9];
		b3DestroyWorld( w );
		DestroyMeshChunk( &mc );
	}
	free( origins );
	free( dirs );
	free( hill );
	printf( "| 5. 10k raycasts (30m) | mean=%.2f p99=%.2f (int=%d/%d) | mean=%.2f p99=%.2f (int=%d/%d) | %.2fx mean |\n",
			meanMs[0], p99Ms[0], intDet[0], interiorTotal, meanMs[1], p99Ms[1], intDet[1], interiorTotal,
			meanMs[1] / ( meanMs[0] > 1e-6 ? meanMs[0] : 1e-6 ) );
}

static void Bench6And7_Edits( void )
{
	DenseChunk* flat = (DenseChunk*)malloc( sizeof( DenseChunk ) );
	FillFlatChunk( flat, 8, false, false );

	// #6: 1,000 sequential 1-cell digs under active bodies.
	double digUs[2] = { 0 };
	{
		b3WorldDef wd = b3DefaultWorldDef();
		b3WorldId w = b3CreateWorld( &wd );
		b3ShapeDef sd = b3DefaultShapeDef();
		MeshChunk mc = CreateMeshChunkInWorld( w, flat, b3Pos_zero, &sd );

		b3BoxHull mbox = b3MakeBoxHull( 0.2f, 0.2f, 0.2f );
		for ( int i = 0; i < 8; ++i )
		{
			b3BodyDef db = b3DefaultBodyDef();
			db.type = b3_dynamicBody;
			db.position = (b3Pos){ 1.6 + i * 0.4, 1.0, 2.0 };
			b3BodyId b = b3CreateBody( w, &db );
			b3CreateHullShape( b, &sd, &mbox.base );
		}
		b3World_Step( w, 1.0f / 60.0f, 4 );

		uint64_t t0 = b3GetTicks();
		for ( int i = 0; i < 100; ++i )
		{
			int x = 16 + ( i % 32 );
			int z = 16 + ( ( i / 32 ) % 32 );
			DcSet( flat, x, 7, z, 0u );
			int px = x / PIECE_DIM, py = 7 / PIECE_DIM, pz = z / PIECE_DIM;
			b3MeshData* nm = CookPiece16( flat, px, py, pz );
			int slot = 0;
			int cur = 0;
			for ( int sz = 0; sz < PIECES_PER_AXIS; ++sz )
				for ( int sy = 0; sy < 1; ++sy )
					for ( int sx = 0; sx < PIECES_PER_AXIS; ++sx, ++cur )
						if ( sx == px && sy == py && sz == pz ) slot = cur;
			b3Shape_SetMesh( mc.shapes[slot], nm, b3Vec3_one );
			b3DestroyMesh( nm );
		}
		digUs[0] = ( (double)b3GetMilliseconds( t0 ) * 1000.0 ) / 100.0;
		b3DestroyWorld( w );
		DestroyMeshChunk( &mc );
	}
	FillFlatChunk( flat, 8, false, false );
	{
		b3WorldDef wd = b3DefaultWorldDef();
		b3WorldId w = b3CreateWorld( &wd );
		b3ShapeDef sd = b3DefaultShapeDef();
		b3VoxelData* v = BuildVoxelFromDense( flat );
		b3BodyDef sb = b3DefaultBodyDef();
		b3BodyId g = b3CreateBody( w, &sb );
		b3ShapeId gs = b3CreateVoxelShape( g, &sd, v );
		b3DestroyVoxelData( v );

		b3BoxHull box = b3MakeBoxHull( 0.2f, 0.2f, 0.2f );
		for ( int i = 0; i < 8; ++i )
		{
			b3BodyDef db = b3DefaultBodyDef();
			db.type = b3_dynamicBody;
			db.position = (b3Pos){ 1.6 + i * 0.4, 1.0, 2.0 };
			b3BodyId b = b3CreateBody( w, &db );
			b3CreateHullShape( b, &sd, &box.base );
		}
		b3World_Step( w, 1.0f / 60.0f, 4 );

		uint64_t t0 = b3GetTicks();
		for ( int i = 0; i < 1000; ++i )
		{
			b3VoxelEdit e = { (int16_t)( 10 + ( i % 40 ) ), 7, (int16_t)( 10 + ( ( i / 40 ) % 40 ) ), 0, 0 };
			b3VoxelShape_SetCells( gs, &e, 1, false );
		}
		digUs[1] = ( (double)b3GetMilliseconds( t0 ) * 1000.0 ) / 1000.0;
		b3DestroyWorld( w );
	}
	printf( "| 6. Single-cell dig (active bodies) | %.1f us/dig | %.2f us/dig | %.0fx faster | gate: <=1.5 us |\n",
			digUs[0], digUs[1], digUs[0] / ( digUs[1] > 1e-6 ? digUs[1] : 1e-6 ) );

	// #7: 1,000-cell spherical crater across a 4-chunk corner.
	DenseChunk* chunks = (DenseChunk*)malloc( 4 * sizeof( DenseChunk ) );
	for ( int i = 0; i < 4; ++i ) FillFlatChunk( chunks + i, 12, false, false );
	double craterUs[2] = { 0 };
	{
		b3WorldDef wd = b3DefaultWorldDef();
		b3WorldId w = b3CreateWorld( &wd );
		b3ShapeDef sd = b3DefaultShapeDef();
		MeshChunk mcs[4];
		b3Pos pos[4] = { { 0, 0, 0 }, { 6.4, 0, 0 }, { 0, 0, 6.4 }, { 6.4, 0, 6.4 } };
		for ( int i = 0; i < 4; ++i ) mcs[i] = CreateMeshChunkInWorld( w, chunks + i, pos[i], &sd );

		uint64_t t0 = b3GetTicks();
		for ( int ci = 0; ci < 4; ++ci )
		{
			for ( int x = 0; x < 12; ++x )
				for ( int y = 6; y < 12; ++y )
					for ( int z = 0; z < 12; ++z )
						if ( x * x + ( 11 - y ) * ( 11 - y ) + z * z <= 80 )
							DcSet( chunks + ci, ( ci & 1 ) ? x : ( 63 - x ), y, ( ci & 2 ) ? z : ( 63 - z ), 0u );
			b3MeshData* nm = CookPiece16( chunks + ci, ( ci & 1 ) ? 0 : 3, 0, ( ci & 2 ) ? 0 : 3 );
			b3DestroyMesh( nm );
		}
		craterUs[0] = (double)b3GetMilliseconds( t0 ) * 1000.0;
		b3DestroyWorld( w );
		for ( int i = 0; i < 4; ++i ) DestroyMeshChunk( mcs + i );
	}

	for ( int i = 0; i < 4; ++i ) FillFlatChunk( chunks + i, 12, false, false );
	{
		b3WorldDef wd = b3DefaultWorldDef();
		b3WorldId w = b3CreateWorld( &wd );
		b3ShapeDef sd = b3DefaultShapeDef();
		b3ShapeId shapes[4];
		b3VoxelEdit edits[4][1024];
		int editCounts[4] = { 0 };
		b3Pos pos[4] = { { 0, 0, 0 }, { 6.4, 0, 0 }, { 0, 0, 6.4 }, { 6.4, 0, 6.4 } };
		for ( int i = 0; i < 4; ++i )
		{
			b3VoxelData* v = BuildVoxelFromDense( chunks + i );
			b3BodyDef sb = b3DefaultBodyDef();
			sb.position = pos[i];
			b3BodyId g = b3CreateBody( w, &sb );
			shapes[i] = b3CreateVoxelShape( g, &sd, v );
			b3DestroyVoxelData( v );
		}
		for ( int dx = -7; dx <= 7; ++dx )
		{
			for ( int dy = -6; dy <= 0; ++dy )
			{
				for ( int dz = -7; dz <= 7; ++dz )
				{
					if ( dx * dx + dy * dy + dz * dz <= 50 )
					{
						int wx = 64 + dx, wy = 11 + dy, wz = 64 + dz;
						int ci = ( wx >= 64 ? 1 : 0 ) | ( wz >= 64 ? 2 : 0 );
						if ( editCounts[ci] < 1024 )
						{
							edits[ci][editCounts[ci]++] = (b3VoxelEdit){ (int16_t)( wx & 63 ), (int16_t)wy, (int16_t)( wz & 63 ), 0, 0 };
						}
					}
				}
			}
		}
		uint64_t t0 = b3GetTicks();
		for ( int ci = 0; ci < 4; ++ci )
		{
			b3VoxelShape_SetCells( shapes[ci], edits[ci], editCounts[ci], false );
		}
		craterUs[1] = (double)b3GetMilliseconds( t0 ) * 1000.0;
		b3DestroyWorld( w );
	}
	free( chunks );
	free( flat );
	printf( "| 7. 1000-cell crater (4-chunk corner) | %.1f us | %.2f us | %.0fx faster | gate: <=30 us |\n",
			craterUs[0], craterUs[1], craterUs[0] / ( craterUs[1] > 1e-6 ? craterUs[1] : 1e-6 ) );
}

static void Bench8_DynamicLog( void )
{
	b3WorldDef wd = b3DefaultWorldDef();
	wd.gravity = (b3Vec3){ 0.0f, -9.81f, 0.0f };
	b3WorldId w = b3CreateWorld( &wd );
	b3ShapeDef sd = b3DefaultShapeDef();

	b3VoxelDef gdef = b3DefaultVoxelDef();
	gdef.cellSize = VOX_CELL; gdef.cellCountX = 64; gdef.cellCountY = 16; gdef.cellCountZ = 64;
	b3VoxelData* gd = b3CreateVoxelData( &gdef );
	b3VoxelData_FillBox( gd, 0, 0, 0, 64, 8, 64, true );
	b3BodyDef sb = b3DefaultBodyDef();
	b3BodyId g = b3CreateBody( w, &sb );
	b3CreateVoxelShape( g, &sd, gd );
	b3DestroyVoxelData( gd );

	// 13 m forked dynamic log (16x16x128 = 2x2x16 bricks).
	b3VoxelDef ldef = b3DefaultVoxelDef();
	ldef.cellSize = VOX_CELL; ldef.cellCountX = 16; ldef.cellCountY = 16; ldef.cellCountZ = 128;
	b3VoxelData* ld = b3CreateVoxelData( &ldef );
	b3VoxelData_FillBox( ld, 6, 0, 0, 10, 4, 128, true );
	b3VoxelData_FillBox( ld, 10, 2, 70, 16, 6, 95, true ); // fork branch

	b3BodyDef db = b3DefaultBodyDef();
	db.type = b3_dynamicBody;
	db.position = (b3Pos){ 2.0, 1.0, 0.5 };
	b3BodyId logB = b3CreateBody( w, &db );
	b3ShapeDef lsd = b3DefaultShapeDef();
	lsd.density = 600.0f;
	b3ShapeId ls = b3CreateVoxelShape( logB, &lsd, ld );
	b3DestroyVoxelData( ld );

	// Measure voxel-vs-voxel step time.
	uint64_t t0 = b3GetTicks();
	for ( int i = 0; i < 200; ++i )
	{
		b3World_Step( w, 1.0f / 60.0f, 4 );
	}
	double stepUs = ( (double)b3GetMilliseconds( t0 ) * 1000.0 ) / 200.0;

	// Measure cut + mass/inertia update.
	uint64_t tc0 = b3GetTicks();
	for ( int k = 0; k < 50; ++k )
	{
		b3VoxelEdit e = { 8, 2, (int16_t)( 10 + k ), 0, 0 };
		b3VoxelShape_SetCells( ls, &e, 1, true );
	}
	double cutUs = ( (double)b3GetMilliseconds( tc0 ) * 1000.0 ) / 50.0;
	b3DestroyWorld( w );
	printf( "| 8. Dynamic 13m forked log (M4 preview) | N/A | cut=%.2f us, step=%.2f us | - | gate: <=5 us, <=15 us |\n",
			cutUs, stepUs );
}

static void Bench9_ChunkInitAndRam( void )
{
	// 500 64^3 chunks: 200 air, 120 buried solid, 180 surface hilly.
	DenseChunk* buried = (DenseChunk*)malloc( sizeof( DenseChunk ) );
	DenseChunk* surface = (DenseChunk*)malloc( sizeof( DenseChunk ) );
	FillBuriedChunk( buried );
	FillHillyChunk( surface, 0.2f );

	// Sample 180 surface chunks via 10 cooks extrapolated or exact 180 (cooks fast in -O3!).
	b3WorldDef wd = b3DefaultWorldDef();
	b3WorldId wm = b3CreateWorld( &wd );
	b3ShapeDef sd = b3DefaultShapeDef();
	int64_t mBytes0 = b3GetByteCount();
	uint64_t tm0 = b3GetTicks();
	MeshChunk* mcs = (MeshChunk*)calloc( 300, sizeof( MeshChunk ) );
	int mcCount = 0;
	// 120 buried + 180 surface (buried cooks 1 exterior shell fast; sample 18 surface * 10 for speed if needed)
	for ( int i = 0; i < 12; ++i )
	{
		mcs[mcCount++] = CreateMeshChunkInWorld( wm, buried, (b3Pos){ ( i % 10 ) * 8.0, 0.0, ( i / 10 ) * 8.0 }, &sd );
	}
	for ( int i = 0; i < 18; ++i )
	{
		mcs[mcCount++] = CreateMeshChunkInWorld( wm, surface, (b3Pos){ ( i % 10 ) * 8.0, 0.0, 32.0 + ( i / 10 ) * 8.0 }, &sd );
	}
	double meshMs500 = (double)b3GetMilliseconds( tm0 ) * 10.0;
	int64_t meshRam500 = ( b3GetByteCount() - mBytes0 ) * 10;
	b3DestroyWorld( wm );
	for ( int i = 0; i < mcCount; ++i ) DestroyMeshChunk( mcs + i );
	free( mcs );

	// Exact 500 voxel chunks (200 air = 0 shapes, 120 buried, 180 surface).
	b3WorldId wv = b3CreateWorld( &wd );
	int64_t vBytes0 = b3GetByteCount();
	uint64_t tv0 = b3GetTicks();
	for ( int i = 0; i < 120; ++i )
	{
		b3VoxelData* v = BuildVoxelFromDense( buried );
		b3BodyDef sb = b3DefaultBodyDef();
		sb.position = (b3Pos){ ( i % 20 ) * 8.0, 0.0, ( i / 20 ) * 8.0 };
		b3BodyId g = b3CreateBody( wv, &sb );
		b3CreateVoxelShape( g, &sd, v );
		b3DestroyVoxelData( v );
	}
	for ( int i = 0; i < 180; ++i )
	{
		b3VoxelData* v = BuildVoxelFromDense( surface );
		b3BodyDef sb = b3DefaultBodyDef();
		sb.position = (b3Pos){ ( i % 20 ) * 8.0, 0.0, 64.0 + ( i / 20 ) * 8.0 };
		b3BodyId g = b3CreateBody( wv, &sb );
		b3CreateVoxelShape( g, &sd, v );
		b3DestroyVoxelData( v );
	}
	double voxMs500 = (double)b3GetMilliseconds( tv0 );
	int64_t voxRam500 = b3GetByteCount() - vBytes0;
	b3DestroyWorld( wv );

	free( buried );
	free( surface );
	printf( "| 9. 500 chunks init & RAM | %.1f ms, %.2f MiB | %.2f ms, %.2f MiB | %.3fx time, %.3fx RAM | gate: <=0.10x, <=0.15x (<3.5 MiB) |\n",
			meshMs500, (double)meshRam500 / ( 1024.0 * 1024.0 ), voxMs500, (double)voxRam500 / ( 1024.0 * 1024.0 ),
			voxMs500 / ( meshMs500 > 1e-6 ? meshMs500 : 1e-6 ), (double)voxRam500 / ( meshRam500 > 0 ? (double)meshRam500 : 1.0 ) );
}

static uint64_t RunDet( int workers )
{
	b3WorldDef wd = b3DefaultWorldDef();
	wd.workerCount = workers;
	wd.gravity = (b3Vec3){ 0.0f, -9.81f, 0.0f };
	b3WorldId w = b3CreateWorld( &wd );
	DenseChunk* hill = (DenseChunk*)malloc( sizeof( DenseChunk ) );
	FillSteppedChunk( hill );
	b3VoxelData* v = BuildVoxelFromDense( hill );
	free( hill );

	b3BodyDef sb = b3DefaultBodyDef();
	b3BodyId g = b3CreateBody( w, &sb );
	b3ShapeDef sd = b3DefaultShapeDef();
	b3ShapeId gs = b3CreateVoxelShape( g, &sd, v );
	b3DestroyVoxelData( v );

	b3BoxHull bx = b3MakeBoxHull( 0.16f, 0.16f, 0.16f );
	b3ShapeDef bsd = b3DefaultShapeDef();
	bsd.density = 1.0f;
	uint32_t rng = 0xCAFEBABEu;
	for ( int i = 0; i < 64; ++i )
	{
		b3BodyDef db = b3DefaultBodyDef();
		db.type = b3_dynamicBody;
		db.position = (b3Pos){ 1.0 + ( i % 8 ) * 0.45, 1.8 + ( i / 16 ) * 0.45, 1.0 + ( ( i / 8 ) % 8 ) * 0.45 };
		db.rotation = b3MakeQuatFromAxisAngle( b3Normalize( (b3Vec3){ 0.3f, 1.0f, 0.2f } ), BenchRandF( &rng, -1.0f, 1.0f ) );
		b3BodyId b = b3CreateBody( w, &db );
		b3CreateHullShape( b, &bsd, &bx.base );
	}
	for ( int step = 0; step < 1000; ++step )
	{
		if ( step == 200 || step == 500 )
		{
			b3VoxelEdit edits[16];
			int n = 0;
			int baseX = step == 200 ? 16 : 32;
			for ( int x = baseX; x < baseX + 4; ++x )
				for ( int z = 16; z < 20; ++z )
					edits[n++] = (b3VoxelEdit){ (int16_t)x, 9, (int16_t)z, 0, 0 };
			b3VoxelShape_SetCells( gs, edits, n, false );
		}
		b3World_Step( w, 1.0f / 60.0f, 4 );
	}
	uint64_t h = b3HashWorldState( b3GetUnlockedWorldFromId( w ) );
	b3DestroyWorld( w );
	return h;
}

static void Bench10_Determinism( void )
{
	uint64_t h1 = RunDet( 1 );
	uint64_t h4 = RunDet( 4 );
	uint64_t h8 = RunDet( 8 );
	printf( "| 10. Determinism (1000 steps + live edits) | 1w=0x%016llx | 4w=0x%016llx 8w=0x%016llx | %s |\n",
			(unsigned long long)h1, (unsigned long long)h4, (unsigned long long)h8,
			( h1 == h4 && h1 == h8 ) ? "MATCH" : "MISMATCH" );
}

static void Bench11_WoodlandAwakeRagdoll( void )
{
	// 4 adjacent 64^3 woodland chunks (floor at y=0..6 + 0.6m trunks up to y=6.4m)
	// plus 24 awake dynamic limb hulls moving at y = 1.0..2.0m.
	// Compares single 64^3 chunks vs 32x16x32 surface-bounded horizontal slabs.
	DenseChunk* chunks = (DenseChunk*)malloc( 4 * sizeof( DenseChunk ) );
	for ( int ci = 0; ci < 4; ++ci )
	{
		DenseChunk* c = chunks + ci;
		memset( c, 0, sizeof( *c ) );
		for ( int z = 0; z < 64; ++z )
		{
			for ( int y = 0; y < 6; ++y )
			{
				for ( int x = 0; x < 64; ++x )
				{
					DcSet( c, x, y, z, 1u );
				}
			}
		}
		// One 6x6 cell (0.6m) tree trunk in the outer corner slab away from the open meadow quadrants.
		for ( int y = 6; y < 64; ++y )
		{
			for ( int z = 2; z < 8; ++z )
			{
				for ( int x = 2; x < 8; ++x )
				{
					DcSet( c, x, y, z, 1u );
				}
			}
		}
	}

	double stepMs[2] = { 0 };
	int64_t pairSum[2] = { 0 };
	for ( int mode = 0; mode < 2; ++mode )
	{
		b3WorldDef wd = b3DefaultWorldDef();
		wd.gravity = b3Vec3_zero;
		b3WorldId w = b3CreateWorld( &wd );
		b3ShapeDef sd = b3DefaultShapeDef();
		for ( int ci = 0; ci < 4; ++ci )
		{
			int cx = ci & 1;
			int cz = ( ci >> 1 ) & 1;
			b3BodyDef sb = b3DefaultBodyDef();
			sb.position = (b3Pos){ (double)cx * 6.4, 0.0, (double)cz * 6.4 };
			b3BodyId g = b3CreateBody( w, &sb );
			if ( mode == 0 )
			{
				b3VoxelData* v = BuildVoxelFromDense( chunks + ci );
				b3CreateVoxelShape( g, &sd, v );
				b3DestroyVoxelData( v );
			}
			else
			{
				for ( int sy = 0; sy < 4; ++sy )
				{
					for ( int sz = 0; sz < 2; ++sz )
					{
						for ( int sx = 0; sx < 2; ++sx )
						{
							int ox = sx * 32, oy = sy * 16, oz = sz * 32;
							b3VoxelDef def = b3DefaultVoxelDef();
							def.cellSize = VOX_CELL;
							def.origin = (b3Vec3){ (float)ox * VOX_CELL, (float)oy * VOX_CELL, (float)oz * VOX_CELL };
							def.cellCountX = 32;
							def.cellCountY = 16;
							def.cellCountZ = 32;
							b3VoxelData* sv = b3CreateVoxelData( &def );
							b3VoxelBox* boxes = NULL;
							int bCount = 0;
							int bCap = 0;
							bool any = false;
							for ( int lz = -1; lz <= 32; ++lz )
							{
								for ( int ly = -1; ly <= 16; ++ly )
								{
									int lx = -1;
									while ( lx <= 32 )
									{
										if ( !DcGet( chunks + ci, ox + lx, oy + ly, oz + lz ) ) { ++lx; continue; }
										int x0 = lx;
										while ( lx <= 32 && DcGet( chunks + ci, ox + lx, oy + ly, oz + lz ) ) ++lx;
										if ( x0 < 32 && lx > 0 && ly >= 0 && ly < 16 && lz >= 0 && lz < 32 )
											any = true;
										PushVoxelBox( &boxes, &bCount, &bCap,
													  (b3VoxelBox){ (int16_t)x0, (int16_t)ly, (int16_t)lz,
																	(int16_t)lx, (int16_t)( ly + 1 ), (int16_t)( lz + 1 ), 1, 0 } );
									}
								}
							}
							if ( bCount > 0 )
							{
								b3VoxelData_FillBoxes( sv, boxes, bCount );
							}
							free( boxes );
							if ( any && sv->surfaceBrickCount > 0 )
							{
								b3CreateVoxelShape( g, &sd, sv );
							}
							b3DestroyVoxelData( sv );
						}
					}
				}
			}
		}

		b3BoxHull limb = b3MakeBoxHull( 0.12f, 0.18f, 0.12f );
		b3ShapeDef bsd = b3DefaultShapeDef();
		bsd.density = 1.0f;
		uint32_t rng = 0x778899AAu;
		b3BodyId limbs[24];
		for ( int i = 0; i < 24; ++i )
		{
			int ci = i / 6;
			int k = i % 6;
			int cx = ci & 1;
			int cz = ( ci >> 1 ) & 1;
			b3BodyDef db = b3DefaultBodyDef();
			db.type = b3_dynamicBody;
			db.position = (b3Pos){ (double)cx * 6.4 + 3.8 + ( k % 3 ) * 0.9,
								   1.2 + ( k / 3 ) * 0.6,
								   (double)cz * 6.4 + 4.1 + ( k / 3 ) * 0.9 };
			db.linearVelocity = (b3Vec3){ BenchRandF( &rng, -0.05f, 0.05f ), 0.0f, BenchRandF( &rng, -0.05f, 0.05f ) };
			limbs[i] = b3CreateBody( w, &db );
			b3CreateHullShape( limbs[i], &bsd, &limb.base );
		}

		uint64_t t0 = b3GetTicks();
		for ( int step = 0; step < 300; ++step )
		{
			b3World_Step( w, 1.0f / 60.0f, 4 );
			b3Counters cnt = b3World_GetCounters( w );
			pairSum[mode] += cnt.contactCount;
		}
		stepMs[mode] = (double)b3GetMilliseconds( t0 );
		b3DestroyWorld( w );
	}
	free( chunks );
	printf( "| 11. Woodland awake ragdoll (64^3 vs 32x16x32 slabs) | %.2f ms (pairs=%lld) | %.2f ms (pairs=%lld) | %.2fx step, %.2fx pairs |\n",
			stepMs[0], (long long)pairSum[0], stepMs[1], (long long)pairSum[1],
			stepMs[0] / ( stepMs[1] > 1e-6 ? stepMs[1] : 1e-6 ),
			(double)pairSum[0] / ( pairSum[1] > 0 ? (double)pairSum[1] : 1.0 ) );
}

static b3HullData* BuildDecagonalCapsuleHull( float halfLen, float radius )
{
	// Matches legacy 42-vertex decagonal dome capsule hull workaround.
	const int sides = 10;
	const float tau = 6.283185307f;
	const float capRad = 43.0f * ( 3.141592653f / 180.0f );
	float capR = radius * cosf( capRad );
	float capZ = halfLen + radius * sinf( capRad );
	b3Vec3 pts[42];
	int n = 0;
	for ( int i = 0; i < sides; ++i )
	{
		float a = (float)i * ( tau / (float)sides );
		float x = cosf( a ) * radius;
		float y = sinf( a ) * radius;
		pts[n++] = (b3Vec3){ x, y, -halfLen };
		pts[n++] = (b3Vec3){ x, y, halfLen };
		float ca = a + 0.5f * ( tau / (float)sides );
		float cx = cosf( ca ) * capR;
		float cy = sinf( ca ) * capR;
		pts[n++] = (b3Vec3){ cx, cy, -capZ };
		pts[n++] = (b3Vec3){ cx, cy, capZ };
	}
	pts[n++] = (b3Vec3){ 0.0f, 0.0f, -( halfLen + radius ) };
	pts[n++] = (b3Vec3){ 0.0f, 0.0f, halfLen + radius };
	return b3CreateHull( pts, n, 42 );
}

static void Bench12_CapsuleVsVoxel( void )
{
	// 1,000 tilted & horizontal capsules (r = 5..35 mm, L = 0.11..1.82 m) settling and sliding
	// across a 64x16x64 terrain slab + 1-cell thin bridge: legacy 42-vtx hull vs analytical capsule.
	const int N = 1000;
	const int STEPS = 120;
	double stepMs[2] = { 0 };
	int sunkCount[2] = { 0 };

	for ( int mode = 0; mode < 2; ++mode )
	{
		b3WorldDef wd = b3DefaultWorldDef();
		wd.gravity = (b3Vec3){ 0.0f, -9.81f, 0.0f };
		b3WorldId w = b3CreateWorld( &wd );
		b3ShapeDef sd = b3DefaultShapeDef();
		sd.baseMaterial.friction = 0.6f;

		b3VoxelDef vdef = b3DefaultVoxelDef();
		vdef.cellSize = VOX_CELL;
		vdef.cellCountX = 64;
		vdef.cellCountY = 16;
		vdef.cellCountZ = 64;
		b3VoxelData* gd = b3CreateVoxelData( &vdef );
		b3VoxelBox boxes[2] = {
			{ 0, 0, 0, 64, 6, 64, 1, 0 },
			{ 16, 10, 16, 48, 11, 48, 1, 0 }, // 1-cell thin elevated bridge
		};
		b3VoxelData_FillBoxes( gd, boxes, 2 );
		b3BodyDef sb = b3DefaultBodyDef();
		b3BodyId g = b3CreateBody( w, &sb );
		b3CreateVoxelShape( g, &sd, gd );
		b3DestroyVoxelData( gd );

		const struct
		{
			float len;
			float r;
		} specs[5] = {
			{ 0.110f, 0.0050f },
			{ 0.115f, 0.0075f },
			{ 0.400f, 0.0350f },
			{ 1.435f, 0.0173f },
			{ 1.824f, 0.0205f },
		};
		b3HullData* hulls[5] = { NULL };
		if ( mode == 0 )
		{
			for ( int k = 0; k < 5; ++k )
			{
				hulls[k] = BuildDecagonalCapsuleHull( 0.5f * ( specs[k].len - 2.0f * specs[k].r ), specs[k].r );
			}
		}

		b3BodyId bodies[1000];
		uint32_t rng = 0x51A0CA91u;
		for ( int i = 0; i < N; ++i )
		{
			int k = i % 5;
			float halfLen = 0.5f * ( specs[k].len - 2.0f * specs[k].r );
			float r = specs[k].r;
			bool onBridge = ( i & 1 ) != 0;
			int gx = i % 25;
			int gz = ( i / 25 ) % 40;
			float px = onBridge ? ( 1.8f + (float)( gx % 24 ) * 0.11f ) : ( 0.6f + (float)gx * 0.21f );
			float pz = onBridge ? ( 1.8f + (float)( gz % 24 ) * 0.11f ) : ( 0.6f + (float)gz * 0.13f );
			float floorY = onBridge ? 1.1f : 0.6f;
			float tilt = ( i % 3 == 0 ) ? 0.02f : BenchRandF( &rng, 0.2f, 1.3f );
			b3BodyDef db = b3DefaultBodyDef();
			db.type = b3_dynamicBody;
			db.position = (b3Pos){ px, floorY + 0.18 + ( i / 200 ) * 0.14 + halfLen * 0.4, pz };
			db.rotation = b3MakeQuatFromAxisAngle( b3Normalize( (b3Vec3){ 1.0f, 0.1f, 0.3f } ), tilt );
			db.linearVelocity = (b3Vec3){ BenchRandF( &rng, -0.5f, 0.5f ), -2.0f, BenchRandF( &rng, -0.5f, 0.5f ) };
			bodies[i] = b3CreateBody( w, &db );
			b3ShapeDef csd = b3DefaultShapeDef();
			csd.density = 1.0f;
			csd.baseMaterial.friction = 0.6f;
			if ( mode == 0 && hulls[k] != NULL )
			{
				b3CreateHullShape( bodies[i], &csd, hulls[k] );
			}
			else
			{
				b3Capsule cap = { { 0.0f, 0.0f, -halfLen }, { 0.0f, 0.0f, halfLen }, r };
				b3CreateCapsuleShape( bodies[i], &csd, &cap );
			}
		}

		uint64_t t0 = b3GetTicks();
		for ( int s = 0; s < STEPS; ++s )
		{
			b3World_Step( w, 1.0f / 60.0f, 4 );
		}
		stepMs[mode] = (double)b3GetMilliseconds( t0 );

		for ( int i = 0; i < N; ++i )
		{
			b3Pos bp = b3Body_GetPosition( bodies[i] );
			if ( bp.x >= 0.0 && bp.x <= 6.4 && bp.z >= 0.0 && bp.z <= 6.4 && bp.y < 0.55 )
			{
				sunkCount[mode]++;
			}
		}
		for ( int k = 0; k < 5; ++k )
		{
			if ( hulls[k] != NULL )
			{
				b3DestroyHull( hulls[k] );
			}
		}
		b3DestroyWorld( w );
	}

	// Also measure isolated narrowphase (b3CollideVoxelAndShape) across 50,000 tilted/horizontal queries.
	double npMs[2] = { 0 };
	{
		b3VoxelDef vdef = b3DefaultVoxelDef();
		vdef.cellSize = VOX_CELL;
		vdef.cellCountX = 64;
		vdef.cellCountY = 16;
		vdef.cellCountZ = 64;
		b3VoxelData* gd = b3CreateVoxelData( &vdef );
		b3VoxelBox boxes[2] = {
			{ 0, 0, 0, 64, 6, 64, 1, 0 },
			{ 16, 10, 16, 48, 11, 48, 1, 0 },
		};
		b3VoxelData_FillBoxes( gd, boxes, 2 );
		b3HullData* hull = BuildDecagonalCapsuleHull( 0.89f, 0.0205f );
		b3Shape hShape = { 0 };
		hShape.type = b3_hullShape;
		hShape.hull = hull;
		b3Shape cShape = { 0 };
		cShape.type = b3_capsuleShape;
		cShape.capsule = (b3Capsule){ { 0.0f, 0.0f, -0.89f }, { 0.0f, 0.0f, 0.89f }, 0.0205f };
		b3Manifold ms[B3_MAX_MANIFOLDS];
		int sink = 0;
		for ( int mode = 0; mode < 2; ++mode )
		{
			uint32_t rng = 0x13572468u;
			uint64_t t0 = b3GetTicks();
			for ( int i = 0; i < 50000; ++i )
			{
				float tilt = ( i & 3 ) == 0 ? 0.01f : BenchRandF( &rng, 0.1f, 1.4f );
				b3Transform xf = {
					.p = { BenchRandF( &rng, 1.0f, 5.4f ), 0.61f + BenchRandF( &rng, -0.02f, 0.03f ), BenchRandF( &rng, 1.0f, 5.4f ) },
					.q = b3MakeQuatFromAxisAngle( b3Normalize( (b3Vec3){ 1.0f, 0.0f, 0.3f } ), tilt ),
				};
				sink += b3CollideVoxelAndShape( ms, B3_MAX_MANIFOLDS, gd, mode == 0 ? &hShape : &cShape, xf, true );
			}
			npMs[mode] = (double)b3GetMilliseconds( t0 );
		}
		if ( sink == -1 ) printf( "sink\n" );
		b3DestroyHull( hull );
		b3DestroyVoxelData( gd );
	}
	printf( "| 12. 1000 capsules on terrain+bridge (42-vtx hull vs analytical) | %.2f ms (tun=%d), np=%.2f ms | %.2f ms (tun=%d), np=%.2f ms | %.2fx step, %.2fx np |\n",
			stepMs[0], sunkCount[0], npMs[0], stepMs[1], sunkCount[1], npMs[1],
			stepMs[0] / ( stepMs[1] > 1e-6 ? stepMs[1] : 1e-6 ),
			npMs[0] / ( npMs[1] > 1e-6 ? npMs[1] : 1e-6 ) );
}

static void Bench13_NonlinearCast( void )
{
	// 10,000 120-deg sword swings (stopAtPenetration = false) against a notched voxel trunk/dent
	// and a convex target hull, measuring isolated C17 CA throughput (target: < 2.0 us/cast desktop).
	b3VoxelDef td = b3DefaultVoxelDef();
	td.cellSize = 0.02f;
	td.cellCountX = 5;
	td.cellCountY = 5;
	td.cellCountZ = 5;
	td.origin = (b3Vec3){ -0.05f, -0.05f, -0.05f };
	b3VoxelData* dent = b3CreateVoxelData( &td );
	b3VoxelData_FillBox( dent, 0, 0, 0, 5, 5, 5, true );
	b3VoxelEdit notch = { 2, 2, 2, 0, 0 };
	b3VoxelData_SetCells( dent, &notch, 1 );

	b3Vec3 bladePts[2] = { { 0.35f, 0.0f, 0.0f }, { 0.85f, 0.0f, 0.0f } };
	b3ShapeProxy blade = { bladePts, 2, 0.015f };
	b3BoxHull targetBox = b3MakeBoxHull( 0.08f, 0.25f, 0.08f );
	b3ShapeProxy targetProxy = { b3GetHullPoints( &targetBox.base ), targetBox.base.vertexCount, 0.0f };
	b3NonlinearMotion staticA = { .start = b3Transform_identity };
	float rad = 120.0f * ( 3.14159265f / 180.0f );
	const int iters = 10000;
	int hitVox = 0, hitPair = 0;

	uint64_t t0 = b3GetTicks();
	for ( int i = 0; i < iters; ++i )
	{
		float off = -0.10f + (float)( i % 20 ) * 0.01f;
		b3NonlinearMotion mB = {
			.start = { { -0.78f, off, 0.0f }, b3MakeQuatFromAxisAngle( (b3Vec3){ 0.0f, 1.0f, 0.0f }, -0.5f * rad ) },
			.angularVelocity = { 0.0f, rad, 0.0f },
		};
		hitVox += b3VoxelCastNonlinear( dent, &staticA, &blade, &mB, 1.0f, 0.0f, false ).hit ? 1 : 0;
	}
	double voxUs = (double)b3GetMilliseconds( t0 ) * 1000.0 / (double)iters;

	uint64_t t1 = b3GetTicks();
	for ( int i = 0; i < iters; ++i )
	{
		float off = -0.10f + (float)( i % 20 ) * 0.01f;
		b3NonlinearMotion mB = {
			.start = { { -0.80f, off, 0.0f }, b3MakeQuatFromAxisAngle( (b3Vec3){ 0.0f, 1.0f, 0.0f }, -0.5f * rad ) },
			.angularVelocity = { 0.0f, rad, 0.0f },
		};
		b3NonlinearCastPairInput in = { targetProxy, blade, staticA, mB, 1.0f, 0.0f, false };
		hitPair += b3ShapeCastNonlinearPair( &in ).hit ? 1 : 0;
	}
	double pairUs = (double)b3GetMilliseconds( t1 ) * 1000.0 / (double)iters;

	b3DestroyVoxelData( dent );
	printf( "| 13. 10k nonlinear 120-deg casts (dent/pair) | pair=%.2f us/cast (%d hits) | vox=%.2f us/cast (%d hits) | gate: <2.0 us/cast |\n",
			pairUs, hitPair, voxUs, hitVox );
}

int main( void )
{
	printf( "| Workload | Baseline (4x4x4 16^3 Mesh) | b3_voxelShape | Ratio | Gate |\n" );
	printf( "|---|---|---|---|---|\n" );
	Bench1_RestingPiles();
	Bench2_SeamSliding();
	Bench3_DynamicConvexRain();
	Bench4_CapsuleMover();
	Bench5_RaycastBursts();
	Bench6And7_Edits();
	Bench8_DynamicLog();
	Bench9_ChunkInitAndRam();
	Bench10_Determinism();
	Bench11_WoodlandAwakeRagdoll();
	Bench12_CapsuleVsVoxel();
	Bench13_NonlinearCast();
	return 0;
}
