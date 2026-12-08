import { reportMetadata, renderReport, printReport } from './report.js';
// Import the only settings the backend developer normally needs to change.
import { API_BASE, DEMO_MODE, ENDPOINTS, IMAGE_FIELD } from './config.js';
// Map model output indices to the five APTOS categories in their original order.
const classes = ['No DR','Mild','Moderate','Severe','Proliferative DR'];
// Store only temporary workspace state; never persist retinal images or passwords in browser storage.
let user = null, selected = null, preview = '', result = null, history = [], busy = false;
// Retain image URLs for completed records until sign-out.
const retained = new Set();
let analysisError = '';
let resultImage = '';
let sequence = 0;
// Locate the main page and header containers.
const app = document.querySelector('#app'), header = document.querySelector('#header');
// Escape server-provided text before inserting it into HTML.
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
// Define reusable navigation links using hash routes, compatible with static hosting.
const link = (path, label, cls='') => `<a class="${cls} ${location.hash==='#'+path?'active':''}" href="#${path}">${label}</a>`;
// Render a consistent brand mark using CSS.
const brand = `<a class="brand" href="#home"><span class="mark"><i></i></span><span>Eye<span class="accent">Scan</span> AI<small>ARTIFICIAL INTELLIGENCE</small></span></a>`;
// Send requests with cookie-based authentication; backend must configure credentialed CORS.
async function api(path, options={}) {
  // Do not manually set multipart Content-Type; the browser supplies its boundary.
  const response = await fetch(API_BASE + path, {credentials:'include', ...options});
  // Reject unsuccessful HTTP responses without exposing sensitive server details.
  if (!response.ok) throw new Error(`Request failed (${response.status}). Please check the API or try again.`);
  // Accept empty successful responses such as logout.
  return response.status === 204 ? null : response.json();
}
// Encode authentication form values as JSON for the backend.
const json = data => ({method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
// Build a reusable section heading.
const heading = (tag,title,description) => `<div class="eyebrow">${tag}</div><h1>${title}</h1><p class="lead">${description}</p>`;
// Show an accessible status message without injecting HTML.
function status(message) { const node=document.querySelector('#status'); if(node) node.textContent=message; }
// Clear selected image and release its temporary browser URL.
function clearImage(){ if(preview && !retained.has(preview)) URL.revokeObjectURL(preview); preview=''; selected=null; analysisError=''; }
// Render public navigation or signed-in navigation according to current state.
function navigation(){ header.innerHTML=`${brand}<nav>${link('about','About the model')}${user ? `${link('overview','Workspace')}${link('history','History')}<button id="logout" class="quiet">Sign out</button>` : `${link('login','Sign in')}${link('register','Create account','button primary')}`}</nav>`; }
// Display the landing page with a retinal-inspired graphic.
function home(){ app.innerHTML=`<section class="hero"><div>${heading('RETINAL INTELLIGENCE','A clearer view.<br><em>Earlier insight.</em>','An AI-powered imaging platform for diabetic retinopathy classification from retinal fundus photographs.')}<div class="actions">${link(user?'overview':'register','Enter workspace','button primary')}${link('about','Explore the model','button secondary')}</div><div class="meta">EfficientNetB0 <span></span> APTOS 2019 <span></span> Five-stage classification</div></div><div class="visual" aria-hidden="true"><div class="orbit o1"></div><div class="orbit o2"></div><div class="retina"></div><div class="scan"></div><span class="visual-label">RETINAL IMAGING / 01</span><span class="visual-note">Concept illustration</span></div></section><section class="features"><article><b>01 / ACQUIRE</b><h3>Fundus image upload</h3><p>Review an existing retinal photograph before analysis.</p></article><article><b>02 / ANALYZE</b><h3>AI classification</h3><p>Inspect the five model output probabilities.</p></article><article><b>03 / INTERPRET</b><h3>Visual explainability</h3><p>Review Grad-CAM when provided by the model service.</p></article></section>`; }
// Render distinct registration and login routes with accessible native form validation.
function auth(register){ app.innerHTML=`<section class="auth"><aside>${heading('ACCOUNT ACCESS','Retinal intelligence, in one workspace.','Upload, analyze and review fundus images in one focused workspace.')}<div class="auth-art"></div></aside><div class="auth-form">${heading('ACCOUNT',register?'Create your account':'Welcome back',register?'Create an account to access EyeScan AI.':'Sign in to continue to your workspace.')}<form id="auth-form">${register?'<label>Full name<input name="name" autocomplete="name" required></label>':''}<label>Email address<input name="email" type="email" autocomplete="email" required></label><label>Password<input name="password" type="password" minlength="8" autocomplete="${register?'new-password':'current-password'}" required></label><button class="primary" type="submit">${register?'Create account':'Sign in'}</button><p id="status" role="status"></p></form><p>${register?'Already registered? '+link('login','Sign in'):'New to EyeScan AI? '+link('register','Create an account')}</p>${DEMO_MODE?'<div class="notice">Preview access is temporary. Use non-sensitive sample credentials.</div>':''}</div></section>`; }
// Render the workspace sidebar and shared dashboard layout.
function workspace(content){ app.innerHTML=`<div class="workspace"><aside class="sidebar"><div class="eyebrow">WORKSPACE</div>${link('overview','Overview')}${link('dashboard','New analysis')}${link('results','Latest results')}${link('profile','User profile')}${link('history','Analysis history')}${link('about','Model information')}<div class="sidebar-bottom"><b>${esc(user?.name || 'User')}</b><small>${DEMO_MODE?'Preview access':'Signed in'}</small></div></aside><section class="work-content">${content}</section></div>`; }
// Display upload controls and a preview of the selected local image.
// Display the current workflow stage; completed stages are informational.
function stepper(stage){return `<div class="stepper" aria-label="Analysis progress">${['Upload','Review','Processing','Results'].map((label,i)=>`<div class="step ${i===stage?'current':i<stage?'done':''}" ${i===stage?'aria-current="step"':''}><span>${i+1}</span><b>${label}</b></div>`).join('')}</div>`;}
// Keep the selected image available when inference fails so the request can be retried.
function dashboard(){
  workspace(`${heading('WORKSPACE / NEW ANALYSIS','Retinal analysis','Upload a fundus photograph, review it, then run the analysis.')}${stepper(busy?2:selected?1:0)}${busy?`<article class="panel processing" role="status"><div class="spinner"></div><h2>Analyzing retinal image</h2><p>Waiting for the analysis service. Results will open automatically.</p></article>`:`<div class="notice">Upload a de-identified fundus photograph only. Ordinary eye or face photographs are not supported.</div><div class="analysis-grid"><article class="panel"><h2>Upload image</h2><label class="drop" id="drop"><span class="upload-symbol">↑</span><strong>${selected?'Replace fundus image':'Choose a fundus image'}</strong><span>or drag and drop here</span><small>JPEG or PNG · Maximum 10 MB</small><input id="file" type="file" accept="image/jpeg,image/png"></label></article><article class="panel"><h2>Review image</h2><div class="preview">${preview?`<img src="${esc(preview)}" alt="Selected fundus photograph">`:'<span>No image selected</span>'}</div><p class="muted">${selected?esc(selected.name):'Upload an image to enable analysis.'}</p><button id="predict" class="primary" ${!selected?'disabled':''}>${analysisError?'Retry analysis':'Run AI analysis'}</button><button id="clear" class="quiet">Clear image</button><p id="status" role="status" class="error">${esc(analysisError)}</p><p class="muted">After analysis, the results page opens automatically.</p></article></div>${DEMO_MODE?'<article class="panel sample-panel"><h3>Sample report</h3><p>Explore the report layout using fixed illustrative values, independent of any uploaded image.</p><button id="sample" class="secondary">View sample report</button></article>':''}`}`);
}
// Accept only supported file types and verify that the browser can decode the image.
async function choose(file){ if(!file||busy)return; if(!['image/jpeg','image/png'].includes(file.type)||file.size>10*1024*1024){status('Choose a JPEG or PNG image under 10 MB.');return;} const url=URL.createObjectURL(file); try{const img=new Image(); img.src=url; await img.decode();}catch{URL.revokeObjectURL(url);status('This image could not be decoded.');return;} clearImage(); selected=file; preview=url; dashboard(); }
// Validate the prediction payload before rendering results.
function validate(data){ const p=data?.probabilities; if(!Array.isArray(p)||p.length!==5||p.some(x=>typeof x!=='number'||!Number.isFinite(x)||x<0||x>1)||Math.abs(p.reduce((a,b)=>a+b,0)-1)>0.02)throw new Error('Invalid probability response from backend.'); const index=p.indexOf(Math.max(...p)); if(data.predicted_class!==index)throw new Error('Prediction class does not match probabilities.'); return {...data,confidence:p[index]}; }
// Send the original file unchanged; RGB conversion, resizing and pixel scaling belong to the backend.
async function predict(){
  if(!selected||busy)return;
  if(DEMO_MODE){analysisError='Analysis service is not connected. Connect the API to run inference.';dashboard();return;}
  busy=true; analysisError=''; dashboard();
  try{
    // Send the original image using the configured multipart field.
    const form=new FormData(); form.append(IMAGE_FIELD,selected);
    const payload=validate(await api(ENDPOINTS.predict,{method:'POST',body:form,signal:AbortSignal.timeout(120000)}));
    // Retain the complete response and original image for session history.
    result={...payload,...reportMetadata(user)}; resultImage=preview; retained.add(preview);
    history.unshift({id:++sequence,date:result.analyzed_at,stage:classes[result.predicted_class],confidence:result.confidence,payload:result,image:resultImage});
    location.hash='results';
  }catch(error){analysisError=error.message||'Analysis failed. Please retry.';}
  finally{busy=false;route();}
}
// Fixed example values are never sent to the API or added to analysis history.
function sampleReport(){result={...reportMetadata(user,true),sample:true,predicted_class:2,confidence:.8,probabilities:[.04,.08,.8,.06,.02]};resultImage='';location.hash='results';}
// Allow only HTTP(S) heatmap URLs from the configured API origin, or embedded PNG/JPEG data.
function heatmap(value){ if(typeof value!=='string')return ''; if(/^data:image\/(png|jpeg);base64,[A-Za-z0-9+/=]+$/.test(value))return value; try{const url=new URL(value,API_BASE);return ['http:','https:'].includes(url.protocol)&&url.origin===new URL(API_BASE).origin?url.href:'';}catch{return '';} }
// Render actual model output and optional Grad-CAM, with validated probabilities.
function results(){ if(!result){workspace(`${heading('RESULTS','No analysis available','Run a new analysis to see model output.')}${link('dashboard','New analysis','button primary')}`);return;} const map=heatmap(result.gradcam_url); const layer=heatmap(result.gradcam_heatmap_url); workspace(`${heading('WORKSPACE / RESULTS','Analysis results','Review classification, confidence and visual explanation.')}${stepper(3)}<p class="muted">Report ID: ${esc(result.report_id)} · ${esc(new Date(result.analyzed_at).toLocaleString())}</p>${result.sample?'<div class="notice">Sample report — illustrative values only. No image was analyzed.</div>':''}<div class="notice">AI-generated results are not a medical diagnosis and require review by a qualified healthcare professional.</div><div class="analysis-grid"><article class="panel"><div class="eyebrow">PREDICTED CLASS / ${result.predicted_class}</div><h2>${classes[result.predicted_class]}</h2><div class="metric">${(result.confidence*100).toFixed(1)}<small>%</small></div><p>Model confidence</p></article><article class="panel"><h2>Class probabilities</h2>${result.probabilities.map((p,i)=>`<div class="prob"><span>${classes[i]}</span><b>${(p*100).toFixed(1)}%</b><div class="track"><i style="width:${p*100}%"></i></div></div>`).join('')}</article></div><article class="panel"><h2>Grad-CAM visualization</h2><div class="analysis-grid"><figure><div class="preview">${resultImage?`<img src="${esc(resultImage)}" alt="Original fundus image">`:'<span>No original image in sample report</span>'}</div><figcaption>Original photograph</figcaption></figure><figure><div class="preview overlay-view">${layer?`<img src="${esc(resultImage)}" alt="Original fundus"><img id="heat-layer" class="heat-layer" src="${esc(layer)}" alt="Model attention heatmap">`:map?`<img src="${esc(map)}" alt="Model-generated Grad-CAM overlay">`:'<span>Heatmap unavailable</span>'}</div><figcaption>Model attention overlay</figcaption>${layer?'<label class="opacity-control">Heatmap opacity <input id="opacity" type="range" min="0" max="100" value="65"></label>':''}</figure></div><p class="muted">Grad-CAM highlights model attention, not verified lesions or causal explanations.</p></article><div class="actions"><button id="export" class="primary">Download report / PDF</button><button id="new-analysis" class="secondary">Start another analysis</button>${link('history','View history','button secondary')}</div>`); }
// Show current-session history only; persistent history requires the backend.
function historyPage(){workspace(`${heading('WORKSPACE / HISTORY','Analysis history','Results from this browser session only.')}<article class="panel">${history.length?`<table><thead><tr><th>Date</th><th>Predicted class</th><th>Confidence</th><th>Report</th></tr></thead><tbody>${history.map(h=>`<tr><td>${esc(new Date(h.date).toLocaleString())}</td><td>${esc(h.stage)}</td><td>${(h.confidence*100).toFixed(1)}%</td><td><button class="quiet" data-record="${h.id}">View details</button></td></tr>`).join('')}</tbody></table>`:'<p>No completed analyses yet.</p>'}</article>`);}
// Document model specifications supplied by the project team.
function about(){const content=`<section class="about">${heading('MODEL INFORMATION','Retinal intelligence','A transparent view of the model and its intended input.')}<div class="features"><article><b>ARCHITECTURE</b><h2>EfficientNetB0</h2><p>Five-class image classification.</p></article><article><b>TRAINING DATA</b><h2>APTOS 2019</h2><p>Retinal fundus photographs.</p></article><article><b>INPUT</b><h2>224 × 224</h2><p>RGB, pixel values 0–255; no additional division by 255.</p></article></div><article class="panel"><h2>Classification scale</h2>${classes.map((c,i)=>`<p>${i} — ${c}</p>`).join('')}</article></section>`;if(user)workspace(content);else app.innerHTML=content;}
// OVERVIEW: counts are derived from successful predictions, in the current session.
function overview(){
  // Build the summary cards from the current session and known model specifications.
  const metrics=[['Completed analyses',history.length],['AI architecture','EfficientNetB0'],['Classification stages',5],['Analysis service',DEMO_MODE?'Not connected':'Configured']];
  // Render a clear entry point, classification scale and recent activity.
  workspace(`${heading('WORKSPACE / OVERVIEW','Dashboard','Manage retinal images, analysis results and recent activity.')}<div class="metrics-grid">${metrics.map(([label,value])=>`<article class="panel stat"><small>${label}</small><strong>${value}</strong></article>`).join('')}</div><section class="overview-hero"><div><div class="eyebrow">RETINAL IMAGING / 01</div><h2>Start a new retinal analysis</h2><p>Upload a fundus photograph to explore AI-powered diabetic retinopathy classification.</p>${link('dashboard','New analysis','button primary')}</div><div class="overview-orbit" aria-hidden="true"></div></section><div class="analysis-grid"><article class="panel"><h2>Classification scale</h2>${classes.map((name,i)=>`<div class="stage-row"><span class="stage-dot stage-${i}"></span><span>Stage ${i}</span><strong>${name}</strong></div>`).join('')}</article><article class="panel"><h2>Recent analyses</h2>${history.length?history.slice(0,5).map(h=>`<div class="stage-row"><span>${esc(new Date(h.date).toLocaleDateString())}</span><strong>${esc(h.stage)}</strong></div>`).join(''):'<div class="empty-state">No completed analyses yet.<br>Start a new analysis to view results here.</div>'}${link('history','View analysis history','button secondary')}</article></div>`);
}
// PROFILE: read the authenticated user returned by /auth/me; never display passwords.
function profile(){
  // Account changes require a separate backend endpoint; this page is intentionally read-only.
  workspace(`${heading('WORKSPACE / ACCOUNT','User profile','Review your workspace account information.')}<article class="panel profile-panel"><div class="avatar">${esc((user?.name||'R').slice(0,1).toUpperCase())}</div><h2>${esc(user?.name||'User')}</h2><label>Email address<input readonly value="${esc(user?.email||'Not provided by server')}"></label><label>Session type<input readonly value="${DEMO_MODE?'Preview access':'Authenticated session'}"></label><p class="muted">Contact your administrator to update account details.</p></article>`);
}
// GRAD-CAM: opacity applies only to a separate aligned heatmap, not a pre-composited overlay.
document.addEventListener('input',event=>{
  // Update the visible layer without changing the original image or model output.
  if(event.target.id==='opacity'){const layer=document.querySelector('#heat-layer');if(layer)layer.style.opacity=Number(event.target.value)/100;}
});
// Route to independent pages and guard workspace routes with session state.
function route(){document.querySelector('#print-report').innerHTML='';if(busy && location.hash!=='#dashboard'){location.hash='dashboard';return;}navigation();const page=location.hash.slice(1)||'home';if(['overview','profile','dashboard','history','results'].includes(page)&&!user){location.hash='login';return;}({home,login:()=>auth(false),register:()=>auth(true),overview,profile,dashboard,history:historyPage,results,about}[page]||home)();}
// Delegate form submission to handle login and registration across route changes.
document.addEventListener('submit',async event=>{if(event.target.id!=='auth-form')return;event.preventDefault();const form=event.target;const button=form.querySelector('button');button.disabled=true;const data=Object.fromEntries(new FormData(form));try{if(DEMO_MODE){if(location.hash==='#register'){location.hash='login';return;}user={name:data.email.split('@')[0],email:data.email};}else if(location.hash==='#register'){await api(ENDPOINTS.register,json(data));location.hash='login';return;}else{await api(ENDPOINTS.login,json(data));user=await api(ENDPOINTS.session);}location.hash='overview';}catch(error){status(error.message);}finally{button.disabled=false;}});
// Delegate button actions, including logout and temporary data cleanup.
document.addEventListener('click',async event=>{const id=event.target.id;const record=event.target.closest('[data-record]');if(record&&!busy){const entry=history.find(h=>h.id===Number(record.dataset.record));if(entry){result=entry.payload;resultImage=entry.image;location.hash='results';if(location.hash==='#results')results();}}if(id==='sample'&&!busy)sampleReport();if(id==='new-analysis'&&!busy){clearImage();location.hash='dashboard';}if(id==='export'&&result){const container=document.querySelector('#print-report');container.innerHTML=renderReport({result,original:resultImage,overlay:heatmap(result.gradcam_url),layer:heatmap(result.gradcam_heatmap_url),classes});await printReport(container);}if(id==='predict')await predict();if(id==='clear'&&!busy){clearImage();dashboard();}if(id==='logout'&&!busy){try{if(!DEMO_MODE)await api(ENDPOINTS.logout,{method:'POST'});user=null;history=[];for(const url of retained)URL.revokeObjectURL(url);retained.clear();clearImage();result=null;resultImage='';location.hash='home';}catch{alert('Sign out failed. Please retry.');}}});
// Handle file picker changes.
document.addEventListener('change',event=>{if(event.target.id==='file')choose(event.target.files[0]);});
// Enable drag-and-drop only inside the upload area.
document.addEventListener('dragover',event=>{if(event.target.closest('#drop'))event.preventDefault();});
// Process a dropped file using the same validation as the picker.
document.addEventListener('drop',event=>{if(event.target.closest('#drop')){event.preventDefault();choose(event.dataTransfer.files[0]);}});
// Re-render on browser navigation.
window.addEventListener('hashchange',route);
// Restore a real server session when available; demo sessions deliberately reset on reload.
if(!DEMO_MODE){try{user=await api(ENDPOINTS.session);}catch{user=null;}}
// Render the initial route.
route();
