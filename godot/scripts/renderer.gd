## Renders FlashMind worlds: one camera, one sun, one sky, and a small cache of built worlds.
##
## Server mode (own_viewport = true): an offscreen SubViewport renders res*SS square
## frames on demand; render() waits for the GPU and returns an RGB8 Image of res x res.
## Play mode (own_viewport = false): draws into the window's viewport every frame.
##
## The camera matches World3D: eye height 5, 90 degree field of view, looking ~10.6
## degrees down (horizon at 26/64 of the frame height). Nothing animates, temporal
## effects are off, and the sky is processed in one go, so a pose always gives the
## same picture.
extends Node

const WorldData = preload("res://scripts/world_data.gd")
const WorldScene = preload("res://scripts/world_scene.gd")
const SS := 2                                  # supersampling for server frames
const PITCH := -0.18540                        # atan(6 / 32): horizon at 26/64
const CACHE := 4

var own_viewport := true
var viewport: Viewport
var root3d: Node3D
var camera: Camera3D
var sun: DirectionalLight3D
var env: Environment
var sky_mat: ShaderMaterial
var scenes := {}                               # seed -> world scene
var order: Array[int] = []                     # least recently used first
var current = null                             # world scene being shown
var flip_v := false                            # read-back comes out upside down (some GL drivers)
var _calibrated := false


func _ready() -> void:
	if own_viewport:
		var sv := SubViewport.new()
		sv.own_world_3d = true
		sv.size = Vector2i(64 * SS, 64 * SS)
		sv.msaa_3d = Viewport.MSAA_4X
		sv.screen_space_aa = Viewport.SCREEN_SPACE_AA_DISABLED
		sv.use_taa = false
		sv.render_target_update_mode = SubViewport.UPDATE_DISABLED
		sv.render_target_clear_mode = SubViewport.CLEAR_MODE_ALWAYS
		add_child(sv)
		viewport = sv
		root3d = Node3D.new()
		sv.add_child(root3d)
	else:
		viewport = get_viewport()
		root3d = Node3D.new()
		add_child(root3d)

	camera = Camera3D.new()
	camera.fov = 90.0
	camera.keep_aspect = Camera3D.KEEP_HEIGHT
	camera.near = 0.1
	camera.far = 1200.0
	root3d.add_child(camera)
	camera.current = true

	sun = DirectionalLight3D.new()
	sun.light_color = Color(1.0, 0.95, 0.86)
	sun.light_energy = 1.25
	sun.shadow_enabled = true
	sun.directional_shadow_max_distance = 140.0
	sun.shadow_blur = 1.5
	root3d.add_child(sun)

	sky_mat = ShaderMaterial.new()
	sky_mat.shader = load("res://shaders/sky.gdshader")
	var sky := Sky.new()
	sky.sky_material = sky_mat
	sky.process_mode = Sky.PROCESS_MODE_QUALITY
	sky.radiance_size = Sky.RADIANCE_SIZE_128
	env = Environment.new()
	env.background_mode = Environment.BG_SKY
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.ambient_light_energy = 0.9
	env.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.tonemap_exposure = 1.05
	env.fog_enabled = true
	env.fog_light_color = Color(0.80, 0.86, 0.92)
	env.fog_density = 0.0055
	env.fog_sky_affect = 0.0
	env.fog_aerial_perspective = 0.35
	env.ssr_enabled = true
	env.ssr_max_steps = 48
	env.ssao_enabled = true
	env.ssao_radius = 1.5
	env.glow_enabled = true
	env.glow_intensity = 0.35
	env.glow_bloom = 0.05
	env.adjustment_enabled = true
	env.adjustment_saturation = 1.15
	var we := WorldEnvironment.new()
	we.environment = env
	root3d.add_child(we)


func show_world(data: WorldData) -> Node3D:
	var s: int = data.seed
	if not scenes.has(s):
		if order.size() >= CACHE:
			var old: int = order.pop_front()
			scenes[old].queue_free()
			scenes.erase(old)
		var node: Node3D = WorldScene.build(data)
		root3d.add_child(node)
		scenes[s] = node
	order.erase(s)
	order.append(s)
	if current != scenes[s]:
		if current != null:
			current.visible = false
		current = scenes[s]
		current.visible = true
		var ce := cos(data.sun_el)
		var dir := Vector3(ce * cos(data.sun_az), sin(data.sun_el), ce * sin(data.sun_az))
		sun.look_at_from_position(dir * 100.0, Vector3.ZERO, Vector3.UP if absf(dir.y) < 0.99 else Vector3.FORWARD)
		sky_mat.set_shader_parameter("cloud_offset", data.cloud_offset)
	return current


func place(pose: Array, collected: PackedByteArray) -> void:
	## Put the camera at a pose (map x, map y, heading) and show the uncollected crystals.
	var x: float = pose[0]
	var y: float = pose[1]
	var yaw := -float(pose[2]) * TAU / WorldData.HEADINGS - PI / 2.0
	camera.rotation_order = EULER_ORDER_YXZ
	camera.rotation = Vector3(PITCH, yaw, 0.0)
	camera.position = Vector3(x, WorldData.EYE, y)
	current.skyline.position = Vector3(x, 0.0, y)
	current.set_collected(collected)


func place_smooth(pos: Vector3, yaw: float) -> void:
	## Play mode: the camera between discrete poses (for tweening); the rules still use the poses.
	camera.rotation_order = EULER_ORDER_YXZ
	camera.rotation = Vector3(PITCH, yaw, 0.0)
	camera.position = pos
	current.skyline.position = Vector3(pos.x, 0.0, pos.z)


func calibrate() -> void:
	## Draw white over the top half of a tiny viewport and read it back: if the white
	## comes back at the bottom, this renderer's read-back is upside down.
	var sv := SubViewport.new()
	sv.size = Vector2i(8, 8)
	sv.render_target_update_mode = SubViewport.UPDATE_ONCE
	var bg := ColorRect.new()
	bg.color = Color.BLACK
	bg.size = Vector2(8, 8)
	sv.add_child(bg)
	var top := ColorRect.new()
	top.color = Color.WHITE
	top.size = Vector2(8, 4)
	sv.add_child(top)
	add_child(sv)
	await RenderingServer.frame_post_draw
	var img := sv.get_texture().get_image()
	flip_v = img.get_pixel(4, 1).v < 0.5 and img.get_pixel(4, 6).v > 0.5
	_calibrated = true
	print("renderer: %s, read-back %s" % [RenderingServer.get_current_rendering_method(),
			"flipped (corrected)" if flip_v else "upright"])
	sv.queue_free()


func render(data: WorldData, pose: Array, collected: PackedByteArray, res: int) -> Image:
	if not _calibrated:
		await calibrate()
	show_world(data)
	place(pose, collected)
	var sv := viewport as SubViewport
	var size := Vector2i(res * SS, res * SS)
	if sv.size != size:
		sv.size = size
	sv.render_target_update_mode = SubViewport.UPDATE_ONCE
	await RenderingServer.frame_post_draw
	var img := sv.get_texture().get_image()
	img.convert(Image.FORMAT_RGB8)
	if flip_v:
		img.flip_y()
	if img.get_width() != res:
		img.resize(res, res, Image.INTERPOLATE_LANCZOS)
	return img
