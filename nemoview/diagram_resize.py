"""Small, dependency-free mouse resize control for the publication diagram."""
import base64
from io import BytesIO
from PIL import Image
import streamlit as st

_RESIZE = st.components.v2.component(
    "nemoview_diagram_resize",
    html="""
<div class="scroll"><div class="canvas"><img alt="Predicted photophysics diagram" draggable="false" />
<button class="handle" aria-label="Resize diagram" title="Drag to resize; arrow keys also resize">↘</button>
</div></div>
""",
    css="""
.scroll {overflow:auto; max-width:100%; padding-bottom:6px;}
.canvas {position:relative; min-width:240px; min-height:160px;}
img {width:100%; height:100%; display:block; object-fit:fill;}
.handle {position:absolute; bottom:0; right:0; width:26px; height:26px;
  cursor:nwse-resize; touch-action:none; border:1px solid #8191a7;
  background:#142033; color:#fff; border-radius:4px; font-size:18px;}
""",
    js="""
export default function({parentElement, data, setStateValue}) {
  const canvas = parentElement.querySelector('.canvas');
  const img = parentElement.querySelector('img');
  const handle = parentElement.querySelector('.handle');
  img.src = 'data:image/png;base64,' + data.image;
  let width = data.value?.width_px || Math.min(parentElement.clientWidth || 480, 680);
  let height = data.value?.height_px || width * data.inches[1] / data.inches[0];
  const paint = () => {canvas.style.width=width+'px'; canvas.style.height=height+'px';};
  paint();
  let start;
  const begin = () => {start={width, height, iw:data.inches[0], ih:data.inches[1]};};
  const limit = (w,h) => {
    width = Math.max(start.width*3.5/start.iw, Math.min(start.width*10/start.iw,w));
    height = Math.max(start.height*1.5/start.ih, Math.min(start.height*10/start.ih,h));
    paint();
  };
  const save = () => setStateValue('value', {
    width_px:width, height_px:height,
    inches:[start.iw*width/start.width, start.ih*height/start.height]
  });
  handle.onpointerdown = e => {
    begin(); start.x=e.clientX; start.y=e.clientY;
    handle.setPointerCapture(e.pointerId); e.preventDefault();
  };
  handle.onpointermove = e => {
    if (!handle.hasPointerCapture(e.pointerId)) return;
    limit(start.width+e.clientX-start.x, start.height+e.clientY-start.y);
  };
  handle.onpointerup = e => {
    if (!handle.hasPointerCapture(e.pointerId)) return;
    handle.releasePointerCapture(e.pointerId); save();
  };
  handle.onpointercancel = e => {
    if (handle.hasPointerCapture(e.pointerId)) handle.releasePointerCapture(e.pointerId);
    width=start.width; height=start.height; paint();
  };
  handle.onkeydown = e => {
    const offsets={ArrowRight:[24,0],ArrowLeft:[-24,0],ArrowDown:[0,24],ArrowUp:[0,-24]};
    if (!offsets[e.key]) return;
    e.preventDefault(); begin(); limit(width+offsets[e.key][0],height+offsets[e.key][1]); save();
  };
  return () => {
    handle.onpointerdown=handle.onpointermove=handle.onpointerup=null;
    handle.onpointercancel=handle.onkeydown=null;
  };
}
""",
)


def diagram_size(key):
    value = st.session_state.get(key, {}).get("value")
    if not isinstance(value, dict):
        return None
    try:
        w, h = map(float, value["inches"])
        return (max(3.5, min(10., w)), max(1.5, min(10., h)))
    except (KeyError, TypeError, ValueError):
        return None


def resizable_diagram(image, key):
    with Image.open(BytesIO(image)) as png:
        width, height = png.size
        dpi = png.info.get("dpi", (600., 600.))
    inches = [width/dpi[0], height/dpi[1]]
    value = st.session_state.get(key, {}).get("value")
    if isinstance(value, dict) and value.get("inches"):
        # The renderer reserves room for a long rate legend. Reflect that
        # minimum height in the preview rather than stretching the image.
        value = dict(value)
        value["width_px"] *= inches[0]/value["inches"][0]
        value["height_px"] *= inches[1]/value["inches"][1]
    _RESIZE(key=key, data={"image":base64.b64encode(image).decode("ascii"),
            "inches":inches, "value":value},
            on_value_change=lambda: None)
