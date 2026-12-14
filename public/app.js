const labels = 'person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush'.split(',')
const canvas = document.querySelector('canvas'), ctx = canvas.getContext('2d')
const statusLine = document.querySelector('figcaption')
const threshold = document.querySelector('#threshold'), file = document.querySelector('#file')
let session, current, version = 0

function overlaps(a,b) {
  const w = Math.max(0, Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x))
  const h = Math.max(0, Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y))
  return w*h / (a.w*a.h+b.w*b.h-w*h) > .45
}

function draw() {
  if (!current) return
  const {img, boxes} = current
  ctx.drawImage(img,0,0,canvas.width,canvas.height)
  const kept = []
  ctx.lineWidth = 4
  ctx.font = 'bold 23px system-ui'
  for (const box of boxes) {
    const {x,y,w,h,c,p} = box
    if (p < threshold.value/100) break
    if (kept.some(b => b.c === c && overlaps(b,box))) continue
    kept.push(box)
    const text = labels[c]+' '+Math.round(p*100)+'%'
    const width = ctx.measureText(text).width+16
    const left = Math.max(0,Math.min(x,canvas.width-width))
    const top = y < 36 ? Math.max(0,y) : y-34
    ctx.fillStyle = ctx.strokeStyle = ['#98ffbb','#ffdc68','#73e3ff'][c%3]
    ctx.strokeRect(x,y,w,h)
    ctx.fillRect(left,top,width,34)
    ctx.fillStyle = '#101a36'
    ctx.fillText(text,left+8,top+25)
  }
  statusLine.textContent = kept.length+' object'+(kept.length===1?'':'s')+' detected'
}

const sample = document.querySelector('#sample')
async function detect(url, preview = false) {
  sample.textContent = 'Try sample'
  statusLine.textContent = 'Loading image…'
  const id = ++version
  current = null
  const img = new Image()
  try {
    img.src = url
    await img.decode()
    if (id !== version) return
    const scale = 640/Math.max(img.width,img.height)
    const w = img.width*scale, h = img.height*scale
    canvas.width = Math.round(w*2)
    canvas.height = Math.round(h*2)
    ctx.drawImage(img,0,0,canvas.width,canvas.height)
    if (url === 'bus.jpg') {
      if (preview) {
        statusLine.textContent = 'Press Try sample to reveal the detections.'
      } else {
        threshold.value = 40
        document.querySelector('#score').textContent = '40%'
        current = {img, boxes: sampleBoxes}
        sample.textContent = 'Hide detections'
        draw()
      }
      return
    }
    statusLine.textContent = session ? 'Detecting…' : 'Loading detection model…'
    const buffer = document.createElement('canvas')
    buffer.width = buffer.height = 640
    const g = buffer.getContext('2d')
    g.fillStyle = '#727272'
    g.fillRect(0,0,640,640)
    g.drawImage(img,(640-w)/2,(640-h)/2,w,h)
    const pixels = g.getImageData(0,0,640,640).data
    const size = 640*640, data = new Float32Array(size*3)
    for(let i=0;i<size;i++) {
      for(let c=0;c<3;c++) data[c*size+i] = pixels[i*4+c]/255
    }
    ort.env.wasm.numThreads = 1
    session ??= ort.InferenceSession.create('yolov8n.onnx')
    const model = await session
    if (id !== version) return
    const result = await model.run({[model.inputNames[0]]:new ort.Tensor('float32',data,[1,3,640,640])})
    if (id !== version) return
    const {data:out,dims} = result[model.outputNames[0]]
    const n = dims[2], boxes = []
    for(let i=0;i<n;i++) {
      let p=0,c=0
      for(let j=0;j<labels.length;j++) {
        const probability = out[(4+j)*n+i]
        if(probability>p) {p=probability;c=j}
      }
      if(p<.1) continue
      const bw=out[2*n+i], bh=out[3*n+i]
      boxes.push({x:2*out[i]-bw-(640-w),y:2*out[n+i]-bh-(640-h),w:2*bw,h:2*bh,p,c})
    }
    current = {img,boxes:boxes.sort((a,b)=>b.p-a.p)}
    draw()
  } catch(error) {
    console.error(error)
    if(id===version) {
      session = null
      statusLine.textContent = img.naturalWidth ? 'Detection failed. Try again or reload.' : 'Choose a valid image.'
    }
  } finally {
    if(url.startsWith('blob:')) URL.revokeObjectURL(url)
  }
}
document.querySelector('#choose').onclick = () => file.click()
file.onchange = () => {
  if(file.files.length) detect(URL.createObjectURL(file.files[0]))
  file.value = ''
}
threshold.oninput = () => {
  document.querySelector('#score').textContent = threshold.value+'%'
  draw()
}
sample.onclick = () => detect('bus.jpg', current?.boxes === sampleBoxes)
detect('bus.jpg', true)
