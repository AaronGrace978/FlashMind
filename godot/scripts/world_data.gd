## The ground truth of one FlashMind world: layout and rules, no rendering.
##
## Same rules as flashmind/sim3d.py (World3D), so the Python models, gates and
## recorder need no change:
##   map        256 x 256 units, wrapping (a torus)
##   pose       [x, y, heading], 16 headings of 22.5 degrees, heading 0 looks along +x
##   actions    0 stay, 1 forward, 2 back, 3 turn left, 4 turn right
##   blocking   lakes, and tree trunks within TRUNK_R of the trunk
##   crystals   ("gems") vanish when you come within GEM_R of them
##
## Everything is generated from the seed with Godot's RandomNumberGenerator, so a seed
## always gives the same world. Map (x, y) is Godot (x, 0, y): y grows "down" the map.
extends RefCounted

const MAP := 256
const STEP := 4.0
const HEADINGS := 16
const EYE := 5.0
const TRUNK_R := 2.5
const GEM_R := 3.0
const N_TREES := 60
const N_GEMS := 40
const WATER_Q := 0.22
const SAND_Q := 0.28

var seed: int
var height := PackedFloat32Array()      # MAP * MAP, in [0, 1], tiles seamlessly
var tint := PackedFloat32Array()        # MAP * MAP, grass colour variation
var water := PackedByteArray()          # MAP * MAP, 1 = lake (blocks)
var sand := PackedByteArray()           # MAP * MAP, 1 = beach
var water_level := 0.0
var sand_level := 0.0
var trees: Array[Vector3] = []          # (x, y, crown radius)
var gems: Array[Vector2] = []           # (x, y)
var gem_kind := PackedInt32Array()      # 0 blue, 1 violet, 2 cyan
var mountains: Array[Vector4] = []      # (azimuth, distance, height, width) of the far ranges
var sun_az := 0.0
var sun_el := 0.0
var cloud_offset := Vector2.ZERO
var start_pose: Array = []              # [x, y, heading]
var start_collected := PackedByteArray()

static var _cache := {}


static func for_seed(s: int) -> RefCounted:
	if not _cache.has(s):
		if _cache.size() > 64:
			_cache.clear()
		var w = load("res://scripts/world_data.gd").new()
		w._generate(s)
		_cache[s] = w
	return _cache[s]


# --- generation ---------------------------------------------------------------------------------

func _periodic_field(rng: RandomNumberGenerator, waves: int, max_k: int) -> PackedFloat32Array:
	## Sum of plane waves with whole-number frequencies: smooth, random, and it tiles exactly.
	var out := PackedFloat32Array()
	out.resize(MAP * MAP)
	var sx := PackedFloat32Array(); sx.resize(MAP)
	var cx := PackedFloat32Array(); cx.resize(MAP)
	var sy := PackedFloat32Array(); sy.resize(MAP)
	var cy := PackedFloat32Array(); cy.resize(MAP)
	for _w in range(waves):
		var a := 0
		var b := 0
		while a == 0 and b == 0:
			a = rng.randi_range(-max_k, max_k)
			b = rng.randi_range(-max_k, max_k)
		var amp := rng.randf_range(0.4, 1.0) / sqrt(float(a * a + b * b))
		var ph := rng.randf() * TAU
		for i in range(MAP):
			var u := TAU * float(a * i) / MAP + ph
			var v := TAU * float(b * i) / MAP
			sx[i] = sin(u); cx[i] = cos(u)
			sy[i] = sin(v); cy[i] = cos(v)
		for y in range(MAP):
			var row := y * MAP
			var syy := sy[y] * amp
			var cyy := cy[y] * amp
			for x in range(MAP):
				out[row + x] += sx[x] * cyy + cx[x] * syy       # amp * sin(u + v)
	var lo := INF
	var hi := -INF
	for v in out:
		lo = minf(lo, v)
		hi = maxf(hi, v)
	for i in range(out.size()):
		out[i] = (out[i] - lo) / (hi - lo + 1e-9)
	return out


func _generate(s: int) -> void:
	seed = s
	var rng := RandomNumberGenerator.new()
	rng.seed = s * 2654435761 + 12345
	height = _periodic_field(rng, 9, 3)
	tint = _periodic_field(rng, 12, 8)
	var sorted := height.duplicate()
	sorted.sort()
	water_level = sorted[int(WATER_Q * sorted.size())]
	sand_level = sorted[int(SAND_Q * sorted.size())]
	water.resize(MAP * MAP)
	sand.resize(MAP * MAP)
	for i in range(MAP * MAP):
		water[i] = 1 if height[i] < water_level else 0
		sand[i] = 1 if height[i] < sand_level and water[i] == 0 else 0

	sun_az = rng.randf() * TAU
	sun_el = deg_to_rad(rng.randf_range(22.0, 34.0))
	cloud_offset = Vector2(rng.randf() * 100.0, rng.randf() * 100.0)

	while trees.size() < N_TREES:
		var x := float(rng.randi_range(0, MAP - 1))
		var y := float(rng.randi_range(0, MAP - 1))
		var c := _cell(x, y)
		if water[c] == 0 and sand[c] == 0:
			trees.append(Vector3(x, y, rng.randf_range(3.0, 5.5)))

	while gems.size() < N_GEMS:
		var x := float(rng.randi_range(0, MAP - 1))
		var y := float(rng.randi_range(0, MAP - 1))
		if water[_cell(x, y)] == 0 and not near_tree(x, y, TRUNK_R + 2.0):
			gems.append(Vector2(x, y))
			gem_kind.append(rng.randi_range(0, 2))

	for i in range(18):
		mountains.append(Vector4(rng.randf() * TAU, rng.randf_range(430.0, 560.0),
				rng.randf_range(55.0, 150.0), rng.randf_range(70.0, 140.0)))

	while true:
		var x := float(rng.randi_range(0, MAP - 1))
		var y := float(rng.randi_range(0, MAP - 1))
		if not blocked(x, y):
			start_pose = [x, y, rng.randi_range(0, HEADINGS - 1)]
			break
	start_collected.resize(N_GEMS)
	start_collected.fill(0)
	collect(start_pose, start_collected)


# --- rules --------------------------------------------------------------------------------------

static func _cell(x: float, y: float) -> int:
	return posmod(int(floor(y)), MAP) * MAP + posmod(int(floor(x)), MAP)


static func wrapped_d2(ax: float, ay: float, bx: float, by: float) -> float:
	var dx := fposmod(ax - bx + MAP / 2.0, MAP) - MAP / 2.0
	var dy := fposmod(ay - by + MAP / 2.0, MAP) - MAP / 2.0
	return dx * dx + dy * dy


func near_tree(x: float, y: float, r: float) -> bool:
	for t in trees:
		if wrapped_d2(t.x, t.y, x, y) < r * r:
			return true
	return false


func blocked(x: float, y: float) -> bool:
	return water[_cell(x, y)] == 1 or near_tree(x, y, TRUNK_R)


func collect(pose: Array, collected: PackedByteArray) -> void:
	for i in range(gems.size()):
		if collected[i] == 0 and wrapped_d2(gems[i].x, gems[i].y, pose[0], pose[1]) <= GEM_R * GEM_R:
			collected[i] = 1


static func forward(heading: int) -> Vector2:
	var a := heading * TAU / HEADINGS
	return Vector2(cos(a), sin(a))


func step(pose: Array, collected: PackedByteArray, action: int) -> Array:
	## Returns the next pose; `collected` is updated in place.
	var x: float = pose[0]
	var y: float = pose[1]
	var h: int = int(pose[2])
	if action == 3 or action == 4:
		h = posmod(h + (1 if action == 4 else -1), HEADINGS)
	elif action == 1 or action == 2:
		var d := STEP if action == 1 else -STEP
		var f := forward(h)
		var nx := snappedf(fposmod(x + d * f.x, MAP), 1e-6)
		var ny := snappedf(fposmod(y + d * f.y, MAP), 1e-6)
		if not blocked(nx, ny):
			x = nx
			y = ny
	var out := [x, y, h]
	collect(out, collected)
	return out


func collected_list(collected: PackedByteArray) -> Array:
	var out := []
	for i in range(collected.size()):
		if collected[i] == 1:
			out.append(i)
	return out
