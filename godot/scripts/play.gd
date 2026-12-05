## Play mode: walk a world yourself, with the same discrete moves the models learn.
##   W / Up      forward        S / Down   back
##   A / Left    turn left      D / Right  turn right
##   Space       stay           N / P      next / previous world      R  restart
##   F12         save a screenshot to user://
## The camera glides between poses for comfort; the debug HUD shows the exact pose.
extends Node

const WorldData = preload("res://scripts/world_data.gd")
const Renderer = preload("res://scripts/renderer.gd")
const GLIDE := 0.09

var world_seed := 0
var data: WorldData
var renderer: Renderer
var pose: Array
var collected := PackedByteArray()
var frame := 0
var last_action := 0
var hud: Label
var _from_pos := Vector3.ZERO
var _from_yaw := 0.0
var _t := 1.0

const NAMES := ["STAY", "W", "S", "A", "D"]


func _ready() -> void:
	renderer = Renderer.new()
	renderer.own_viewport = false
	add_child(renderer)
	var layer := CanvasLayer.new()
	add_child(layer)
	var panel := PanelContainer.new()
	panel.position = Vector2(16, 16)
	var style := StyleBoxFlat.new()
	style.bg_color = Color(0.08, 0.1, 0.14, 0.72)
	style.set_corner_radius_all(6)
	style.set_content_margin_all(10)
	panel.add_theme_stylebox_override("panel", style)
	layer.add_child(panel)
	hud = Label.new()
	hud.add_theme_font_size_override("font_size", 18)
	panel.add_child(hud)
	_load(world_seed)


func _load(s: int) -> void:
	world_seed = s
	data = WorldData.for_seed(s)
	pose = data.start_pose.duplicate()
	collected = data.start_collected.duplicate()
	frame = 0
	renderer.show_world(data)
	renderer.place(pose, collected)
	_t = 1.0
	_hud()


func _yaw(h: int) -> float:
	return -float(h) * TAU / WorldData.HEADINGS - PI / 2.0


func _act(a: int) -> void:
	_from_pos = renderer.camera.position
	_from_yaw = renderer.camera.rotation.y
	var before := pose
	pose = data.step(pose, collected, a)
	# glide the short way round across the wrap
	var dx: float = pose[0] - before[0]
	var dy: float = pose[1] - before[1]
	if absf(dx) > WorldData.MAP / 2.0 or absf(dy) > WorldData.MAP / 2.0:
		_from_pos = Vector3(pose[0], WorldData.EYE, pose[1])
	renderer.current.set_collected(collected)
	last_action = a
	frame += 1
	_t = 0.0
	_hud()


func _process(delta: float) -> void:
	if _t >= 1.0:
		return
	_t = minf(_t + delta / GLIDE, 1.0)
	var to := Vector3(pose[0], WorldData.EYE, pose[1])
	var to_yaw := _yaw(pose[2])
	var yaw := lerp_angle(_from_yaw, to_yaw, _t)
	renderer.place_smooth(_from_pos.lerp(to, _t), yaw)
	if _t >= 1.0:
		renderer.place(pose, collected)


func _unhandled_input(ev: InputEvent) -> void:
	var key := ev as InputEventKey
	if key == null or not key.pressed:
		return
	match key.keycode:
		KEY_W, KEY_UP: _act(1)
		KEY_S, KEY_DOWN: _act(2)
		KEY_A, KEY_LEFT: _act(3)
		KEY_D, KEY_RIGHT: _act(4)
		KEY_SPACE: _act(0)
		KEY_N: _load(world_seed + 1)
		KEY_P: _load(maxi(world_seed - 1, 0))
		KEY_R: _load(world_seed)
		KEY_F12:
			var path := "user://flashmind_%d_%d.png" % [world_seed, frame]
			get_viewport().get_texture().get_image().save_png(path)
			print("saved ", ProjectSettings.globalize_path(path))


func _hud() -> void:
	var got := data.collected_list(collected).size()
	hud.text = "DEBUG HUD\nMODE: Play   WORLD: %d\nPOSE: (X: %.1f, Y: %.1f)\nHEADING: %d (%.1f°)\nACTION: [%s]\nCRYSTALS: %d / %d\nFRAME: %d" % [
		world_seed, pose[0], pose[1], pose[2], pose[2] * 360.0 / WorldData.HEADINGS,
		NAMES[last_action], got, data.gems.size(), frame]
