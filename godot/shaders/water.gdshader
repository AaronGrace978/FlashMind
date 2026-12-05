// FlashMind lake: a calm, mirror-like surface that works on every renderer.
// The sky is "reflected" as emission weighted by a Fresnel term (more mirror at grazing
// angles), small static ripples come from a world-space normal map, and the sun gives a
// sharp specular glint. Forward+ adds screen-space reflections of the shore on top.
// No TIME: the water is still, so the same pose always gives the same frame.
shader_type spatial;
render_mode cull_disabled;

uniform vec3 deep : source_color = vec3(0.08, 0.30, 0.52);
uniform vec3 shallow : source_color = vec3(0.22, 0.58, 0.72);
uniform vec3 sky_zenith : source_color = vec3(0.20, 0.43, 0.85);
uniform vec3 sky_haze : source_color = vec3(0.72, 0.82, 0.93);

float hash(vec2 p) {
	return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

float noise(vec2 p) {
	vec2 i = floor(p);
	vec2 f = fract(p);
	vec2 u = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x),
			mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x), u.y);
}

void fragment() {
	vec3 wp = (INV_VIEW_MATRIX * vec4(VERTEX, 1.0)).xyz;
	vec2 q = wp.xz * 0.55;
	vec2 g = vec2(noise(q) - noise(q + vec2(3.1, 1.7)), noise(q + vec2(7.3, 2.9)) - noise(q + vec2(5.2, 8.4)));
	g += 0.5 * vec2(noise(q * 2.7 + 11.0) - noise(q * 2.7 + 4.0), noise(q * 2.7 + 19.0) - noise(q * 2.7 + 23.0));
	NORMAL_MAP = vec3(0.5 + 0.10 * g.x, 0.5 + 0.10 * g.y, 1.0);
	float facing = clamp(dot(normalize(NORMAL), VIEW), 0.0, 1.0);
	float fres = 0.12 + 0.88 * pow(1.0 - facing, 3.0);
	vec3 sky = mix(sky_haze, sky_zenith, 0.45);
	ALBEDO = mix(shallow, deep, 0.65) * (1.0 - fres);
	EMISSION = sky * fres * 0.95;
	ROUGHNESS = 0.03;
	METALLIC = 0.0;
	SPECULAR = 0.9;
}
