import { Ollama } from 'ollama-typescript/client';

const client = new Ollama({ host: process.env.OLLAMA_HOST });
const model = 'smollm2:135m';
const messages = [{ role: 'user', content: 'Get the weather for Paris.' }];
const options = { temperature: 0, num_predict: 40 };

// This example keeps its weather data local and illustrative.
const weather = new Map([
  ['Paris', '18 °C and sunny'],
  ['Rome', '20 °C and cloudy'],
]);
const tools = [
  {
    type: 'function',
    function: {
      name: 'weather',
      parameters: {
        type: 'object',
        properties: { city: { enum: [...weather.keys()] } },
        required: ['city'],
      },
    },
  },
];

const { message } = await client.chat({
  model,
  messages,
  tools,
  options,
  tool_choice: 'required',
  parallel_tool_calls: false,
});
const call = message.tool_calls[0].function;
const city = call.arguments.city;
if (call.name !== 'weather' || !weather.has(city)) throw Error('Expected a known city');
const observation = weather.get(city);
console.log('Local lookup', call.name, city, observation);
messages.push(
  message,
  { role: 'tool', tool_name: call.name, content: observation },
  {
    role: 'user',
    content: 'Extract the temperature in Celsius and conditions from the weather result as JSON.',
  },
);
const format = {
  type: 'object',
  properties: {
    celsius: { type: 'integer', minimum: -50, maximum: 60 },
    conditions: { enum: ['sunny', 'cloudy', 'rainy', 'snowy'] },
  },
  required: ['celsius', 'conditions'],
};
const reply = await client.chat({ model, messages, format, options });
const { celsius, conditions } = JSON.parse(reply.message.content);
const reported = `${celsius} °C and ${conditions}`;
if (reported === observation) {
  console.log(`${city} is ${reported}.`);
} else {
  console.log('Using the original observation for', city, observation);
}
