## Builds the look of a world from its WorldData: low-poly, flat-shaded, vertex-coloured.
##
##   Tiles     the 256 x 256 map, built once and instanced 3 x 3 so the wrap is seamless
##             (terrain, lake, grass, pines, crystals)
##   Skyline   far mountain ranges; the renderer moves it with the camera, so the
##             mountains sit "at infinity" like a skybox but still catch the sun
##
## The ground is flat at y = 0 wherever you can walk (the camera height is exact);
## lake beds dip below the water plane.
extends Node3D

const WorldData = preload("res://scripts/world_data.gd")

const CELL := 2.0                       # terrain grid spacing (world units)
const GRASS_PER_TILE := 42000            # drawn only within GRASS_RANGE of the camera
const GRASS_CHUNK := 32.0
const GRASS_RANGE := 58.0
const WATER_Y := -0.25

const GRASS_A := Color(90 / 255.0, 172 / 255.0, 52 / 255.0)
const GRASS_B := Color(50 / 255.0, 138 / 255.0, 46 / 255.0)
const GRASS_TIP := Color(176 / 255.0, 228 / 255.0, 86 / 255.0)
const SAND := Color(232 / 255.0, 212 / 255.0, 152 / 255.0)
const LAKE_BED := Color(40 / 255.0, 90 / 255.0, 110 / 255.0)
const BARK := Color(105 / 255.0, 74 / 255.0, 48 / 255.0)
const PINE_A := Color(22 / 255.0, 88 / 255.0, 48 / 255.0)
const PINE_B := Color(44 / 255.0, 130 / 255.0, 60 / 255.0)
const ROCK := Color(84 / 255.0, 94 / 255.0, 138 / 255.0)
const SNOW := Color(240 / 255.0, 244 / 255.0, 252 / 255.0)
const CRYSTAL := [Color(90 / 255.0, 190 / 255.0, 255 / 255.0), Color(160 / 255.0, 90 / 255.0, 255 / 255.0), Color(120 / 255.0, 240 / 255.0, 255 / 255.0)]

var data: WorldData
var skyline: Node3D
var gem_nodes: Array = []               # gem_nodes[i] = the 9 copies of crystal i


static func build(d: WorldData) -> Node3D:
	var s = load("res://scripts/world_scene.gd").new()
	s.data = d
	s.name = "World_%d" % d.seed
	s._build()
	return s


func set_collected(collected: PackedByteArray) -> void:
	for i in range(gem_nodes.size()):
		for n in gem_nodes[i]:
			n.visible = collected[i] == 0


# --- materials ----------------------------------------------------------------------------------

static func _vc_material(rough := 0.9, cull := BaseMaterial3D.CULL_DISABLED) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.vertex_color_use_as_albedo = true
	m.vertex_color_is_srgb = true        # our colours are sRGB (as picked); without this they render washed out
	m.roughness = rough
	m.cull_mode = cull
	return m


# --- geometry helpers (unindexed triangles => flat, faceted shading) ---------------------------

static func _tri(st: SurfaceTool, a: Vector3, b: Vector3, c: Vector3, ca: Color, cb: Color, cc: Color) -> void:
	# Godot's front faces are clockwise seen from outside.
	st.set_color(ca); st.add_vertex(a)
	st.set_color(cb); st.add_vertex(b)
	st.set_color(cc); st.add_vertex(c)


static func _frustum(st: SurfaceTool, center: Vector3, r0: float, r1: float, y0: float, y1: float,
		segs: int, c0: Color, c1: Color, jitter: PackedFloat32Array = PackedFloat32Array(), twist := 0.0) -> void:
	## A cone or truncated cone (r1 = 0 gives a point), flat shaded.
	for i in range(segs):
		var a0 := TAU * i / segs + twist
		var a1 := TAU * (i + 1) / segs + twist
		var j0 := 1.0 if jitter.is_empty() else jitter[i]
		var j1 := 1.0 if jitter.is_empty() else jitter[(i + 1) % segs]
		var b0 := center + Vector3(cos(a0) * r0 * j0, y0, sin(a0) * r0 * j0)
		var b1 := center + Vector3(cos(a1) * r0 * j1, y0, sin(a1) * r0 * j1)
		var t0 := center + Vector3(cos(a0) * r1 * j0, y1, sin(a0) * r1 * j0)
		var t1 := center + Vector3(cos(a1) * r1 * j1, y1, sin(a1) * r1 * j1)
		_tri(st, b0, t0, b1, c0, c1, c0)
		if r1 > 0.0:
			_tri(st, b1, t0, t1, c0, c1, c1)


# --- build --------------------------------------------------------------------------------------

func _build() -> void:
	var tile := Node3D.new()
	tile.name = "Tile"
	tile.add_child(_terrain())
	tile.add_child(_water())
	tile.add_child(_grass())
	tile.add_child(_pines())
	tile.add_child(_crystals())
	var tiles := Node3D.new()
	tiles.name = "Tiles"
	add_child(tiles)
	for i in range(data.gems.size()):
		gem_nodes.append([])
	for dy in [-1, 0, 1]:
		for dx in [-1, 0, 1]:
			var t: Node3D = tile if (dx == 0 and dy == 0) else tile.duplicate()
			t.position = Vector3(dx * WorldData.MAP, 0, dy * WorldData.MAP)
			tiles.add_child(t)
			var g := t.get_node("Crystals")
			for i in range(data.gems.size()):
				gem_nodes[i].append(g.get_child(i))
	skyline = _skyline()
	add_child(skyline)


func _h(x: float, y: float) -> float:
	return data.height[WorldData._cell(x, y)]


func _terrain() -> MeshInstance3D:
	var n := int(WorldData.MAP / CELL)
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var pos := []
	var col := []
	for j in range(n + 1):
		for i in range(n + 1):
			var x := i * CELL
			var y := j * CELL
			var h := _h(x, y)
			var t := data.tint[WorldData._cell(x, y)]
			var c := GRASS_A.lerp(GRASS_B, clampf((t - 0.35) / 0.3, 0, 1))
			c = c.darkened(0.12 * clampf((h - 0.75) / 0.2, 0, 1))
			var sp := fposmod(sin(i * 12.9898 + j * 78.233) * 43758.5453, 1.0)
			c = c.lerp(GRASS_TIP, 0.14 * sp).darkened(0.06 * (1.0 - sp))
			var z := 0.0
			if h < data.water_level:
				var depth := clampf((data.water_level - h) / 0.08, 0, 1)
				z = -0.6 - 2.2 * depth
				c = SAND.lerp(LAKE_BED, depth)
			elif h < data.sand_level:
				c = SAND
			pos.append(Vector3(x, z, y))
			col.append(c)
	for j in range(n):
		for i in range(n):
			var a := j * (n + 1) + i
			var b := a + 1
			var c := a + n + 1
			var d := c + 1
			_tri(st, pos[a], pos[b], pos[c], col[a], col[b], col[c])
			_tri(st, pos[b], pos[d], pos[c], col[b], col[d], col[c])
	st.generate_normals()
	var mi := MeshInstance3D.new()
	mi.name = "Terrain"
	mi.mesh = st.commit()
	mi.material_override = _vc_material(0.95)
	return mi


func _water() -> MeshInstance3D:
	var pm := PlaneMesh.new()
	pm.size = Vector2(WorldData.MAP, WorldData.MAP)
	var m := ShaderMaterial.new()
	m.shader = load("res://shaders/water.gdshader")
	var mi := MeshInstance3D.new()
	mi.name = "Water"
	mi.mesh = pm
	mi.material_override = m
	mi.position = Vector3(WorldData.MAP / 2.0, WATER_Y, WorldData.MAP / 2.0)
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	return mi


func _grass() -> Node3D:
	## Dense grass in 32 x 32 chunks; each chunk is drawn only near the camera, so the
	## foreground is lush and the cost stays low (the terrain colours carry the distance).
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var root_c := Color(0.45, 0.45, 0.45)
	var mid := Color(0.8, 0.8, 0.8)
	# a curved blade in three segments, dark at the root, bright at the tip
	_tri(st, Vector3(-0.16, 0, 0), Vector3(-0.1, 0.45, 0.05), Vector3(0.16, 0, 0), root_c, mid, root_c)
	_tri(st, Vector3(0.16, 0, 0), Vector3(-0.1, 0.45, 0.05), Vector3(0.1, 0.45, 0.05), root_c, mid, mid)
	_tri(st, Vector3(-0.1, 0.45, 0.05), Vector3(-0.05, 0.78, 0.17), Vector3(0.1, 0.45, 0.05), mid, Color.WHITE, mid)
	_tri(st, Vector3(0.1, 0.45, 0.05), Vector3(-0.05, 0.78, 0.17), Vector3(0.06, 0.78, 0.17), mid, Color.WHITE, Color.WHITE)
	_tri(st, Vector3(-0.05, 0.78, 0.17), Vector3(0.02, 1.0, 0.38), Vector3(0.06, 0.78, 0.17), Color.WHITE, Color.WHITE, Color.WHITE)
	st.generate_normals()
	var blade := st.commit()
	var mat := _vc_material(0.75, BaseMaterial3D.CULL_DISABLED)
	var n := int(WorldData.MAP / GRASS_CHUNK)
	var xs := []
	var cs := []
	for _k in range(n * n):
		xs.append([])
		cs.append([])
	var rng := RandomNumberGenerator.new()
	rng.seed = data.seed * 7919 + 17
	for _i in range(GRASS_PER_TILE):
		var x := rng.randf() * WorldData.MAP
		var y := rng.randf() * WorldData.MAP
		var c := WorldData._cell(x, y)
		var yaw := rng.randf() * TAU
		var tilt := rng.randf_range(-0.3, 0.3)
		var hgt := rng.randf_range(0.9, 2.4)
		var wid := rng.randf_range(0.8, 1.5)
		var shade := rng.randf()
		if data.water[c] == 1 or data.sand[c] == 1:
			continue
		var b := Basis(Vector3.UP, yaw).rotated(Vector3(1, 0, 0), tilt).scaled(Vector3(wid, hgt, 1.0))
		var cx := int(x / GRASS_CHUNK)
		var cy := int(y / GRASS_CHUNK)
		var k := cy * n + cx
		var center := Vector3((cx + 0.5) * GRASS_CHUNK, 0, (cy + 0.5) * GRASS_CHUNK)
		xs[k].append(Transform3D(b, Vector3(x, 0, y) - center))
		var t := data.tint[c]
		cs[k].append(GRASS_B.lerp(GRASS_TIP, shade * 0.85).lerp(GRASS_A, clampf(t - 0.3, 0, 0.5)))
	var root := Node3D.new()
	root.name = "Grass"
	for k in range(n * n):
		if xs[k].is_empty():
			continue
		var mm := MultiMesh.new()
		mm.transform_format = MultiMesh.TRANSFORM_3D
		mm.use_colors = true
		mm.mesh = blade
		mm.instance_count = xs[k].size()
		for i in range(xs[k].size()):
			mm.set_instance_transform(i, xs[k][i])
			mm.set_instance_color(i, cs[k][i])
		var mmi := MultiMeshInstance3D.new()
		mmi.multimesh = mm
		mmi.material_override = mat
		mmi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		mmi.position = Vector3((k % n + 0.5) * GRASS_CHUNK, 0, (int(k / n) + 0.5) * GRASS_CHUNK)
		mmi.visibility_range_end = GRASS_RANGE
		root.add_child(mmi)
	return root


func _pines() -> Node3D:
	## Same crown sizes as World3D: centre height 5.2 + 1.1 r, vertical semi-axis 1.1 r + 0.8.
	var root := Node3D.new()
	root.name = "Pines"
	var mat := _vc_material(0.85)
	var rng := RandomNumberGenerator.new()
	rng.seed = data.seed * 104729 + 3
	for t: Vector3 in data.trees:
		var r := t.z
		var ch := 5.2 + 1.1 * r
		var rz := 1.1 * r + 0.8
		var st := SurfaceTool.new()
		st.begin(Mesh.PRIMITIVE_TRIANGLES)
		_frustum(st, Vector3.ZERO, 0.75, 0.5, 0.0, ch - rz + 0.6, 6, BARK.darkened(0.2), BARK)
		var green := PINE_A.lerp(PINE_B, rng.randf())
		var tiers := 3 + rng.randi_range(0, 1)
		# foliage starts above eye height: the rules let the camera stand 2.5 units from a trunk,
		# well inside the crown's radius, so lower branches would fill the whole view
		var bottom := maxf(ch - rz, WorldData.EYE + 1.2)
		var top := ch + rz + 1.5
		for k in range(tiers):
			var f0 := float(k) / tiers
			var y0 := lerpf(bottom, top - 2.5, f0)
			var y1 := y0 + (top - bottom) * 0.55
			var rad := r * (1.15 - 0.3 * f0)
			var jit := PackedFloat32Array()
			for _s in range(7):
				jit.append(rng.randf_range(0.82, 1.12))
			_frustum(st, Vector3.ZERO, rad, 0.0, y0, y1, 7, green.darkened(0.45), green.lightened(0.22),
					jit, rng.randf() * TAU)
		st.generate_normals()
		var mi := MeshInstance3D.new()
		mi.mesh = st.commit()
		mi.material_override = mat
		mi.position = Vector3(t.x, 0, t.y)
		root.add_child(mi)
	return root


func _crystals() -> Node3D:
	var root := Node3D.new()
	root.name = "Crystals"
	var rng := RandomNumberGenerator.new()
	rng.seed = data.seed * 15485863 + 11
	var mats := []
	for c in CRYSTAL:
		var m := StandardMaterial3D.new()
		m.albedo_color = c
		m.metallic = 0.2
		m.roughness = 0.15
		m.emission_enabled = true
		m.emission = c
		m.emission_energy_multiplier = 1.1
		m.rim_enabled = true
		m.rim = 0.6
		mats.append(m)
	for i in range(data.gems.size()):
		var st := SurfaceTool.new()
		st.begin(Mesh.PRIMITIVE_TRIANGLES)
		var shards := rng.randi_range(3, 5)
		for k in range(shards):
			var lean := Vector3(rng.randf_range(-0.35, 0.35), 1.0, rng.randf_range(-0.35, 0.35)).normalized()
			var base := Vector3(rng.randf_range(-0.5, 0.5), 0, rng.randf_range(-0.5, 0.5))
			var hgt := rng.randf_range(2.0, 4.2) * (1.0 if k == 0 else 0.68)
			var rad := rng.randf_range(0.32, 0.58)
			_shard(st, base, lean, rad, hgt)
		st.generate_normals()
		var mi := MeshInstance3D.new()
		mi.name = "G%d" % i
		mi.mesh = st.commit()
		mi.material_override = mats[data.gem_kind[i]]
		mi.position = Vector3(data.gems[i].x, 0, data.gems[i].y)
		root.add_child(mi)
	return root


static func _shard(st: SurfaceTool, base: Vector3, axis: Vector3, rad: float, hgt: float) -> void:
	## A hexagonal prism with a pointed tip, leaning along `axis`.
	var side := axis.cross(Vector3(0, 0, 1)).normalized()
	if side.length() < 0.1:
		side = Vector3(1, 0, 0)
	var fwd := axis.cross(side).normalized()
	var body := hgt * 0.72
	var w := Color.WHITE
	for i in range(6):
		var a0 := TAU * i / 6.0
		var a1 := TAU * (i + 1) / 6.0
		var d0 := (side * cos(a0) + fwd * sin(a0)) * rad
		var d1 := (side * cos(a1) + fwd * sin(a1)) * rad
		var b0 := base + d0
		var b1 := base + d1
		var t0 := base + axis * body + d0
		var t1 := base + axis * body + d1
		var tip := base + axis * hgt
		_tri(st, b0, t0, b1, w, w, w)
		_tri(st, b1, t0, t1, w, w, w)
		_tri(st, t0, tip, t1, w, w, w)


func _skyline() -> Node3D:
	var root := Node3D.new()
	root.name = "Skyline"
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var rng := RandomNumberGenerator.new()
	rng.seed = data.seed * 32452843 + 5
	for m: Vector4 in data.mountains:
		var c := Vector3(cos(m.x) * m.y, -2.0, sin(m.x) * m.y)
		var jit := PackedFloat32Array()
		for i in range(7):
			jit.append(rng.randf_range(0.7, 1.25))
		var snowline := 0.62 if m.z > 90.0 else 2.0       # only the tall ones keep snow
		var hs := m.z * snowline
		if snowline < 1.0:
			_frustum(st, c, m.w, m.w * (1.0 - snowline), 0.0, hs, 7, ROCK.darkened(0.15), ROCK, jit)
			_frustum(st, c, m.w * (1.0 - snowline), 0.0, hs, m.z, 7, SNOW.darkened(0.05), SNOW, jit)
		else:
			_frustum(st, c, m.w, 0.0, 0.0, m.z, 7, ROCK.darkened(0.2), ROCK.lightened(0.1), jit)
	st.generate_normals()
	var mi := MeshInstance3D.new()
	mi.mesh = st.commit()
	mi.material_override = _vc_material(1.0)
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	root.add_child(mi)
	return root
