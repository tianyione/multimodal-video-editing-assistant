// 本地工程浏览器联调脚本。会修改已有工程项目的版本和导出文件。
const path = require('path');
const root = path.resolve(__dirname, '..');
const {chromium} = require(path.join(root, 'data', 'cache', 'ui-check', 'node_modules', 'playwright-core'));
const assert = require("node:assert");
const base = process.env.VIDEO_ASSISTANT_BASE_URL || "http://127.0.0.1:8000";
(async()=>{
const browser=await chromium.launch({headless:true,channel:"msedge"});
try {
const page=await browser.newPage({viewport:{width:1440,height:940}});
page.on('pageerror', console.error);
const failedResponses=[];
page.on('response', r=>{if(r.status()>=400){failedResponses.push({url:r.url(),status:r.status()});console.log(r.url(),r.status())}});
page.setDefaultTimeout(75000);
async function click(name){
  await page.getByRole('button',{name,exact:true}).click();
  await page.locator('.status:not(.busy)').waitFor();
  console.log(await page.locator('.status').innerText());
}
await page.goto(`${base}/?project=570d62a88841`);
await page.waitForSelector('.download');
await page.locator('textarea').fill("第一个视频前3秒和第二个视频后4秒，交叉淡化，导出480p");
await click("生成剪辑方案");
await page.locator('.clip button[title=右移]').first().click();
await page.getByLabel("片段2结束秒").fill("2");
await click("保存版本");
await click("渲染并预览");
await page.waitForSelector('.download');
console.log(await page.locator('.caption').innerText());
assert((await page.locator('.caption').innerText()).includes("5.52"));
await page.goto(`${base}/?project=c45bc5fbcf53`);
await page.waitForSelector('.download');
await page.getByLabel('搜索镜头').fill('办公室面试');
await click('搜索');
console.log(await page.locator('article').first().innerText());
assert((await page.locator('article').first().innerText()).includes("office"));
await click('返回素材');
await page.locator('textarea').fill('帮我把森林、瀑布和海边日落的镜头找出来，按照这个顺序拼接成一段15秒的风景视频，镜头之间使用淡入淡出转场，导出1080P视频');
await click("生成剪辑方案");
assert(!failedResponses.some(item=>item.status===422 && item.url.includes('/plan')), '海边日落方案不应触发 422 降级');
console.log(await page.locator('.clipTitle').allInnerTexts());
assert((await page.locator('.clipTitle').allInnerTexts()).some(title=>title.includes('海边日落')), '海边日落候选应进入自动方案');
console.log(await page.locator('.timeline h2').innerText());
assert((await page.locator('.timeline h2').innerText()).includes("15.00"));
await click("渲染并预览");
await page.waitForSelector('.download');
await page.waitForFunction(()=>document.querySelector('video')?.readyState>=2);
const data=await page.locator('video').evaluate(async v=>{v.muted=true;await v.play(); v.currentTime=10; return [v.videoWidth,v.videoHeight,v.duration,v.src]});
console.log(data);
assert(data[0]===1920 && Math.abs(data[2]-15)<.1);
await page.waitForFunction(()=>document.querySelector('video').currentTime>10.5);
await page.locator('video').evaluate(v=>v.pause());
await page.screenshot({path:'data/cache/ui-check/studio.png',fullPage:true});
const [download]=await Promise.all([page.waitForEvent('download'),page.locator('.download').click()]);
await download.saveAs('data/cache/ui-check/landscape.mp4');
await page.reload();
await page.waitForSelector('.download');
console.log(await page.locator('.caption').innerText());
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});


