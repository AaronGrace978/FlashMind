## godot --path godot -- --selftest [--out DIR]
## Checks the rules and that rendering is deterministic, writes sample frames, exits 0 / 1.
extends Node

const WorldData = preload("res://scripts/world_data.gd")
const Renderer = preload("res://scripts/renderer.gd")

var out_dir := "user://selftest"
var _fails := 0


func _check(ok: bool, what: String) -> void:
	print(("PASS  " if ok else "FAIL  ") + what)
	if not ok:
		_fails += 1


func _ready() -> void:
	DirAccess.make_dir_recursive_absolute(out_dir)
	var t0 := Time.get_ticks_msec()
	var a: WorldData = WorldData.for_seed(5)
	print("world generated in %d ms" % (Time.get_ticks_msec() - t0))
	var b = load("res://scripts/world_data.gd").new()
	b._generate(5)
	_check(a.trees == b.trees and a.gems == b.gems and a.start_pose == b.start_pose, "a seed always gives the same world")
	_check(WorldData.for_seed(6).trees != a.trees, "different seeds give different worlds")
	_check(not a.blocked(a.start_pose[0], a.start_pose[1]), "the start pose is free")

	var undo := true
	var col: PackedByteArray = a.start_collected.duplicate()
	for act in [3, 4]:
		var p := a.step(a.start_pose, col, act)
		p = a.step(p, col, 4 if act == 3 else 3)
		undo = undo and p == a.start_pose
	var p := a.start_pose
	for i in range(WorldData.HEADINGS):
		p = a.step(p, col, 4)
	_check(undo and p == a.start_pose, "turns undo each other and a full turn comes back")

	var blocked := 0
	var picked := 0
	var rng := RandomNumberGenerator.new()
	rng.seed = 1
	for ep in range(30):
		var q: Array = a.start_pose
		var c: PackedByteArray = a.start_collected.duplicate()
		var act := 1
		for t in range(60):
			if rng.randf() > 0.8:
				act = rng.randi_range(0, 4)
			var before := q
			q = a.step(q, c, act)
			if act in [1, 2] and q == before:
				blocked += 1
		picked += a.collected_list(c).size()
	_check(blocked > 0, "water and trunks block (%d blocked moves)" % blocked)
	_check(picked > 0, "crystals get collected (%d)" % picked)

	var r: Renderer = Renderer.new()
	add_child(r)
	await get_tree().process_frame
	t0 = Time.get_ticks_msec()
	var img1: Image = await r.render(a, a.start_pose, a.start_collected, 128)
	var t1 := Time.get_ticks_msec()
	var img2: Image = await r.render(a, a.start_pose, a.start_collected, 128)
	var t2 := Time.get_ticks_msec()
	img1.save_png(out_dir.path_join("seed5_start.png"))
	_check(img1.get_width() == 128 and img1.get_format() == Image.FORMAT_RGB8, "frames are 128 x 128 RGB8")
	_check(img1.get_data() == img2.get_data(), "the same pose renders the same frame (first %d ms, then %d ms)" % [t1 - t0, t2 - t1])
	var turned: Image = await r.render(a, a.step(a.start_pose, col.duplicate(), 4), a.start_collected, 128)
	_check(turned.get_data() != img1.get_data(), "turning changes the frame")
	var q: Array = a.start_pose
	var c2: PackedByteArray = a.start_collected.duplicate()
	for i in range(12):
		var shot: Image = await r.render(a, q, c2, 128)
		shot.save_png(out_dir.path_join("seed5_walk_%02d.png" % i))
		q = a.step(q, c2, 1 if i % 4 != 3 else 4)
	print("frames written to ", ProjectSettings.globalize_path(out_dir))
	print("selftest: %s" % ("OK" if _fails == 0 else "%d FAILED" % _fails))
	get_tree().quit(0 if _fails == 0 else 1)
