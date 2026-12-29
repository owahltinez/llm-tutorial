import { initMancha } from "mancha/browser";
import { CHAPTERS } from "./chapters";

initMancha({ target: "body", css: ["utils"], state: { chapters: CHAPTERS } });
